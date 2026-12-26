// ncx_tree_plan.hpp - Cleanroom tree-structured speculative verify planning & exact lossless SpecInfer verifier.
// Used by ncx_spec2.inc and directly unit-tested by nc_unit_test.cpp.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include "ncx_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace ncx {

// Build optimal GDP tail-call DFS schedule (TreeGdpPlan) and DSA ancestor descriptor (NcTreeAttn)
// for any rooted tree of n <= 8 nodes (parent[0] = -1, 0 <= parent[i] < i for 1 <= i < n).
// Theorem: For every rooted tree with n <= 8 nodes, visiting leaf children first (TREE_GDP_LEAF, zero live-state mutation)
// and recursing on non-leaf children in ascending subtree-size order with tail-call on the largest child requires
// AT MOST ONE LDS checkpoint (save stack depth <= 1) — zero extra global VRAM and 0-ULP bit-exact with sequential T=1!
inline bool build_tree_plans(const int* parent, int n, TreeGdpPlan& gdp_plan, strata::nemochonk::NcTreeAttn& attn) {
    gdp_plan = TreeGdpPlan{};
    attn = strata::nemochonk::NcTreeAttn{};
    if (n < 1 || n > 8 || parent[0] != -1) return false;

    int children[8][8];
    int n_ch[8] = {};
    for (int i = 1; i < n; ++i) {
        const int p = parent[i];
        if (p < 0 || p >= i) return false;
        children[p][n_ch[p]++] = i;
    }

    // 1. Build NcTreeAttn ancestor paths & depths
    attn.active = 1;
    attn.n = (uint8_t)n;
    for (int i = 0; i < n; ++i) {
        uint8_t rev[8];
        int len = 0;
        for (int cur = i; cur >= 0; cur = parent[cur]) {
            if (len >= 8) return false;
            rev[len++] = (uint8_t)cur;
        }
        attn.depth[i] = (uint8_t)(len - 1);
        for (int k = 0; k < len; ++k) attn.path[i][k] = rev[len - 1 - k];
    }

    // 2. Compute subtree sizes bottom-up (topological order guarantees i > parent[i])
    int sub_sz[8];
    for (int i = 0; i < n; ++i) sub_sz[i] = 1;
    for (int i = n - 1; i >= 1; --i) sub_sz[parent[i]] += sub_sz[i];

    // 3. Emit tail-call DFS schedule
    int step = 0;
    int save_depth = 0;
    bool ok = true;
    struct Dfs {
        const int (*children)[8];
        const int* n_ch;
        const int* sub_sz;
        TreeGdpPlan& plan;
        int& step;
        int& save_depth;
        bool& ok;
        void run(int u, uint8_t enter_flags) {
            if (!ok || step >= 8) { ok = false; return; }
            if (n_ch[u] == 0) {
                plan.node[step] = (uint8_t)u;
                plan.flags[step] = (uint8_t)(enter_flags | TREE_GDP_LEAF);
                ++step;
                return;
            }
            plan.node[step] = (uint8_t)u;
            plan.flags[step] = enter_flags;
            ++step;

            // Emit all leaf children immediately (0 state mutation, 0 checkpoint needed)
            int nonleaf[8];
            int nl = 0;
            for (int k = 0; k < n_ch[u]; ++k) {
                const int c = children[u][k];
                if (n_ch[c] == 0) {
                    if (step >= 8) { ok = false; return; }
                    plan.node[step] = (uint8_t)c;
                    plan.flags[step] = TREE_GDP_LEAF;
                    ++step;
                } else {
                    nonleaf[nl++] = c;
                }
            }
            if (nl == 0) return;
            if (nl == 1) {
                run(nonleaf[0], 0);
                return;
            }
            // Sort non-leaf children by ascending subtree size so the smallest subtrees (size <= 3,
            // which can never themselves fork!) run while u is saved, and the largest runs last as a tail-call.
            for (int a = 0; a < nl; ++a) {
                for (int b = a + 1; b < nl; ++b) {
                    if (sub_sz[nonleaf[b]] < sub_sz[nonleaf[a]]) std::swap(nonleaf[a], nonleaf[b]);
                }
            }
            if (save_depth >= 1) { ok = false; return; }
            ++save_depth;
            run(nonleaf[0], TREE_GDP_SAVE);
            for (int k = 1; k + 1 < nl; ++k) {
                run(nonleaf[k], TREE_GDP_RESTORE);
            }
            // Tail-call on largest non-leaf child: restore frees the checkpoint slot BEFORE recursing!
            --save_depth;
            run(nonleaf[nl - 1], TREE_GDP_RESTORE);
        }
    };
    Dfs dfs{children, n_ch, sub_sz, gdp_plan, step, save_depth, ok};
    dfs.run(0, 0);
    if (!ok || step != n) return false;
    gdp_plan.n = (uint8_t)step;
    return true;
}

// Compact top-8 draft proposal distribution for lossless stochastic speculative sampling (Leviathan/Chen + SpecInfer).
struct TreeDraftDist {
    int n = 0;
    int ids[8] = {};
    double q[8] = {};
    double q_chosen = 1.0;
    double prob_of(int tok) const {
        for (int i = 0; i < n; ++i) if (ids[i] == tok) return q[i];
        return 0.0;
    }
};

// Draw a sibling token WITHOUT REPLACEMENT from base distribution `base`, excluding tokens in `excl[0..n_excl-1]`.
// Sets `out_dist` to the exact conditional distribution q_next(v) = base(v) / (1 - sum_{e in excl} base(e)) for v not in excl.
// Returns false if remaining probability mass <= 1e-12 (no distinct valid candidate remains).
inline bool draw_sibling_without_replacement(const TreeDraftDist& base, const int* excl, int n_excl,
                                             std::mt19937_64& draft_rng, TreeDraftDist& out_dist, int& out_tok) {
    out_dist = TreeDraftDist{};
    double sum = 0.0;
    int cnt = 0;
    for (int i = 0; i < base.n; ++i) {
        const int tk = base.ids[i];
        bool skip = false;
        for (int j = 0; j < n_excl; ++j) if (excl[j] == tk) { skip = true; break; }
        if (skip || !(base.q[i] > 0.0) || !std::isfinite(base.q[i])) continue;
        out_dist.ids[cnt] = tk;
        out_dist.q[cnt] = base.q[i];
        sum += base.q[i];
        ++cnt;
    }
    if (cnt <= 0 || !(sum > 1e-12) || !std::isfinite(sum)) return false;
    out_dist.n = cnt;
    int last_pos = 0;
    for (int i = 0; i < cnt; ++i) {
        out_dist.q[i] /= sum;
        if (out_dist.q[i] > 0.0) last_pos = i;
    }
    const double r = std::uniform_real_distribution<double>(0.0, 1.0)(draft_rng);
    double c = 0.0;
    int pick = last_pos;
    for (int i = 0; i < cnt; ++i) {
        c += out_dist.q[i];
        if (r < c && out_dist.q[i] > 0.0) { pick = i; break; }
    }
    out_dist.q_chosen = out_dist.q[pick];
    out_tok = out_dist.ids[pick];
    return true;
}

// Exact lossless multi-branch SpecInfer / Leviathan-Chen verification step at ONE tree node.
// Given target distribution (p_ids[0..m_cnt-1], p_probs[0..m_cnt-1]) and M sibling drafts
// (sib_tok[0..M-1], sib_dist[0..M-1]) drawn sequentially (without replacement or independently):
//   - Tests j = 0..M-1: accepts sibling j with prob min(1, p_cur(d_j) / q_j(d_j)).
//   - On reject, updates residual p_cur <- norm(max(p_cur - q_j, 0)) and proceeds to j + 1.
//   - If all M siblings reject, draws bonus token from final residual p_cur.
// Theorem: Marginal output distribution == p IDENTICALLY (TV == 0) for any M >= 1 and any valid draft distributions!
// Returns accepted sibling index in [0..M-1], or -1 if all rejected (in which case `out_bonus` holds the sampled bonus token).
inline int verify_siblings_lossless(const int* p_ids, const double* p_probs, int m_cnt,
                                    const int* sib_tok, const TreeDraftDist* sib_dist, int M,
                                    std::mt19937_64& rng, int& out_bonus) {
    double p_cur[512];
    const int n = std::min(m_cnt, 512);
    for (int i = 0; i < n; ++i) p_cur[i] = p_probs[i];

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto sample_pcur = [&]() -> int {
        int last_pos = 0;
        for (int i = 0; i < n; ++i) if (p_cur[i] > 0.0) last_pos = i;
        const double u = u01(rng);
        double c = 0.0;
        for (int i = 0; i < n; ++i) {
            c += p_cur[i];
            if (u <= c && p_cur[i] > 0.0) return p_ids[i];
        }
        return p_ids[last_pos];
    };

    for (int j = 0; j < M; ++j) {
        const int d_tok = sib_tok[j];
        const TreeDraftDist& dd = sib_dist[j];
        double pd = 0.0;
        for (int i = 0; i < n; ++i) {
            if (p_ids[i] == d_tok) { pd = p_cur[i]; break; }
        }
        const double qd = dd.q_chosen;
        const bool accept = (pd > 0.0) && (pd >= qd || u01(rng) * qd < pd);
        if (accept) {
            out_bonus = d_tok;
            return j;
        }
        // Reject: p_cur <- norm(max(p_cur - q_j, 0))
        double res_p[512];
        double rsum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double diff = p_cur[i] - dd.prob_of(p_ids[i]);
            res_p[i] = (diff > 0.0) ? diff : 0.0;
            rsum += res_p[i];
        }
        if (rsum > 0.0 && std::isfinite(rsum)) {
            const double inv = 1.0 / rsum;
            for (int i = 0; i < n; ++i) p_cur[i] = res_p[i] * inv;
        } else {
            // Numerically degenerate p_cur <= q_j everywhere: draw from pre-step p_cur defensively.
            out_bonus = sample_pcur();
            return -1;
        }
    }
    out_bonus = sample_pcur();
    return -1;
}

}  // namespace ncx
