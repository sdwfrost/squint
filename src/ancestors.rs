use std::collections::HashMap;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
#[cfg(target_arch = "wasm32")]
use crate::wasm_rayon_shim::*;
use serde::{Deserialize, Serialize};

use crate::alphabet::{
    byte_to_aa_mask, byte_to_nt_mask, GeneticCode, SeqMode, AA_CHARS, AA_PROPERTIES, NT_CHARS,
};
use crate::models::{
    build_mechanistic_aa_niche_generators, build_purine_pyrimidine_nt_generator,
    build_telescoping_codon_matrix, default_background_pi, matrix_exp_stochastic,
};
use crate::multiseq::ColumnScale;
use crate::storage::{ArchComponent, ArchSeq, HierarchicalArchive};

const DYADIC4_RATES: [f64; 4] = [4.0 / 15.0, 8.0 / 15.0, 16.0 / 15.0, 32.0 / 15.0];

#[derive(Debug, Clone, Default)]
pub struct AncestorsOptions {
    pub fixed_tree_newick: Option<String>,
    pub component_id: Option<usize>,
    pub optimize_branch_lengths: bool,
}

impl AncestorsOptions {
    pub fn with_defaults() -> Self {
        Self {
            fixed_tree_newick: None,
            component_id: None,
            optimize_branch_lengths: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AncestralSiteProfile {
    pub col_index: usize,
    pub scale: ColumnScale,
    pub present: bool,
    pub is_gap: bool,
    pub map_state: String,
    pub map_posterior: f64,
    pub entropy_bits: f64,
    pub probs: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AncestralNodeReport {
    pub node_id: usize,
    pub label: String,
    pub descendant_leaves: Vec<String>,
    pub map_sequence: String,
    pub map_sequence_global_core: String,
    pub mean_map_posterior: f64,
    pub mean_entropy_bits: f64,
    pub num_present_cols: usize,
    pub sites: Vec<AncestralSiteProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AncestralBubbleProfile {
    pub bubble_idx: usize,
    pub split_node_id: usize,
    pub split_label: String,
    pub left_clade_size: usize,
    pub right_clade_size: usize,
    pub left_mean_len: f64,
    pub right_mean_len: f64,
    pub left_mean_hydro: f64,
    pub right_mean_hydro: f64,
    pub left_mean_charge: f64,
    pub right_mean_charge: f64,
    pub dominant_biophys_class: Option<String>,
    pub macro_biophys_gain_nats: f64,
    pub delta_hydropathy: f64,
    pub delta_charge: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentAncestorsReport {
    pub component_id: usize,
    pub mode: SeqMode,
    pub alphabet: Vec<String>,
    pub log_likelihood: f64,
    pub tree_length: f64,
    pub newick_tree: String,
    pub nodes: Vec<AncestralNodeReport>,
    pub bubble_profiles: Vec<AncestralBubbleProfile>,
}

// -----------------------------------------------------------------------------
// Compact Newick Parser for Optional Fixed Topologies (--tree)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ParsedNwkNode {
    label: String,
    branch_len: f64,
    has_len: bool,
    children: Vec<ParsedNwkNode>,
}

fn parse_nwk_subtree(bytes: &[u8], pos: &mut usize) -> Result<ParsedNwkNode, String> {
    let skip_ws = |p: &mut usize| {
        while *p < bytes.len() && bytes[*p].is_ascii_whitespace() {
            *p += 1;
        }
    };
    let read_label = |p: &mut usize| -> Result<String, String> {
        skip_ws(p);
        if *p >= bytes.len() {
            return Ok(String::new());
        }
        if bytes[*p] == b'\'' || bytes[*p] == b'"' {
            let q = bytes[*p];
            *p += 1;
            let mut out = String::new();
            while *p < bytes.len() {
                if bytes[*p] == q {
                    if q == b'\'' && *p + 1 < bytes.len() && bytes[*p + 1] == b'\'' {
                        out.push('\'');
                        *p += 2;
                        continue;
                    }
                    *p += 1;
                    return Ok(out);
                }
                out.push(bytes[*p] as char);
                *p += 1;
            }
            return Err("Unterminated quoted Newick label".to_string());
        }
        let start = *p;
        while *p < bytes.len()
            && !matches!(
                bytes[*p],
                b'(' | b')' | b',' | b':' | b';' | b'[' | b']'
            )
            && !bytes[*p].is_ascii_whitespace()
        {
            *p += 1;
        }
        Ok(String::from_utf8_lossy(&bytes[start..*p]).into_owned())
    };
    let skip_comment = |p: &mut usize| {
        skip_ws(p);
        while *p < bytes.len() && bytes[*p] == b'[' {
            let mut depth = 1usize;
            *p += 1;
            while *p < bytes.len() && depth > 0 {
                if bytes[*p] == b'[' {
                    depth += 1;
                } else if bytes[*p] == b']' {
                    depth -= 1;
                }
                *p += 1;
            }
            skip_ws(p);
        }
    };

    skip_comment(pos);
    let mut children = Vec::new();
    if *pos < bytes.len() && bytes[*pos] == b'(' {
        *pos += 1;
        loop {
            children.push(parse_nwk_subtree(bytes, pos)?);
            skip_comment(pos);
            if *pos < bytes.len() && bytes[*pos] == b',' {
                *pos += 1;
                continue;
            }
            if *pos < bytes.len() && bytes[*pos] == b')' {
                *pos += 1;
                break;
            }
            return Err(format!("Expected ',' or ')' in Newick near byte {}", *pos));
        }
    }
    skip_comment(pos);
    let label = read_label(pos)?;
    skip_comment(pos);
    let mut branch_len = 0.0;
    let mut has_len = false;
    if *pos < bytes.len() && bytes[*pos] == b':' {
        *pos += 1;
        skip_comment(pos);
        let start = *pos;
        while *pos < bytes.len()
            && !matches!(bytes[*pos], b',' | b')' | b';' | b'[')
            && !bytes[*pos].is_ascii_whitespace()
        {
            *pos += 1;
        }
        let s = String::from_utf8_lossy(&bytes[start..*pos]);
        branch_len = s
            .trim()
            .parse::<f64>()
            .map_err(|e| format!("Invalid Newick branch length '{}': {e}", s))?;
        has_len = true;
    }
    Ok(ParsedNwkNode {
        label,
        branch_len,
        has_len,
        children,
    })
}

#[derive(Debug, Clone)]
struct WorkingNode {
    node_id: usize,
    is_leaf: bool,
    label: String,
    left: Option<usize>,
    right: Option<usize>,
    len_left: f64,
    len_right: f64,
    local_seq_idx: Option<usize>,
    desc_leaves: Vec<usize>,
}

#[derive(Debug, Clone)]
struct WorkingTree {
    root: usize,
    nodes: Vec<WorkingNode>,
}

fn fill_desc_leaves(nodes: &mut [WorkingNode], u: usize) -> Vec<usize> {
    if nodes[u].is_leaf {
        let d = vec![nodes[u].local_seq_idx.unwrap()];
        nodes[u].desc_leaves = d.clone();
        return d;
    }
    let l = nodes[u].left.unwrap();
    let r = nodes[u].right.unwrap();
    let mut dl = fill_desc_leaves(nodes, l);
    let dr = fill_desc_leaves(nodes, r);
    dl.extend(dr);
    dl.sort_unstable();
    nodes[u].desc_leaves = dl.clone();
    dl
}

fn format_newick_node(nodes: &[WorkingNode], u: usize) -> String {
    let nd = &nodes[u];
    if nd.is_leaf {
        return nd.label.clone();
    }
    let l = nd.left.unwrap();
    let r = nd.right.unwrap();
    format!(
        "({}:{:.5},{}:{:.5}){}",
        format_newick_node(nodes, l),
        nd.len_left,
        format_newick_node(nodes, r),
        nd.len_right,
        nd.label
    )
}

fn build_working_tree_from_archive(comp: &ArchComponent, seqs: &[&ArchSeq]) -> WorkingTree {
    let m = comp.seq_ids.len();
    let mut nodes: Vec<WorkingNode> = Vec::with_capacity(comp.tree_nodes.len());
    for tn in &comp.tree_nodes {
        let label = if let Some(loc) = tn.local_seq_idx {
            seqs[loc].name.clone()
        } else {
            tn.label.clone()
        };
        nodes.push(WorkingNode {
            node_id: tn.node_id,
            is_leaf: tn.is_leaf,
            label,
            left: tn.left_node_id,
            right: tn.right_node_id,
            len_left: tn.len_left.max(0.0),
            len_right: tn.len_right.max(0.0),
            local_seq_idx: tn.local_seq_idx,
            desc_leaves: Vec::with_capacity(m),
        });
    }
    let root = comp.root_node_id;
    let _ = fill_desc_leaves(&mut nodes, root);
    WorkingTree { root, nodes }
}

fn parse_fixed_working_tree(
    nwk_str: &str,
    seqs: &[&ArchSeq],
) -> Result<WorkingTree, String> {
    let mut trimmed = nwk_str.trim();
    if let Some(first_line) = trimmed.lines().find(|l| !l.trim().is_empty()) {
        trimmed = first_line.trim();
    }
    // Extract Newick portion if multiple lines exist
    let nwk_clean = nwk_str.trim();
    let mut pos = 0usize;
    let parsed = parse_nwk_subtree(nwk_clean.as_bytes(), &mut pos)?;
    let _ = trimmed;

    let m = seqs.len();
    let mut lower_to_loc: HashMap<String, usize> = HashMap::with_capacity(m);
    for (loc, s) in seqs.iter().enumerate() {
        lower_to_loc.insert(s.name.to_ascii_lowercase(), loc);
    }

    let mut leaf_nodes: Vec<Option<WorkingNode>> = vec![None; m];
    let mut int_nodes: Vec<WorkingNode> = Vec::with_capacity(m.saturating_sub(1));
    let mut any_has_len = false;

    fn convert_node(
        pn: &ParsedNwkNode,
        seqs: &[&ArchSeq],
        lower_to_loc: &HashMap<String, usize>,
        leaf_nodes: &mut [Option<WorkingNode>],
        int_nodes: &mut Vec<WorkingNode>,
        any_has_len: &mut bool,
        m: usize,
    ) -> Result<(usize, f64), String> {
        if pn.has_len && pn.branch_len > 0.0 {
            *any_has_len = true;
        }
        let bl = if pn.has_len {
            pn.branch_len.max(0.0)
        } else {
            0.05
        };
        if pn.children.is_empty() {
            let key = pn.label.trim().to_ascii_lowercase();
            let loc = *lower_to_loc
                .get(&key)
                .ok_or_else(|| format!("Tree leaf '{}' does not match component sequences", pn.label))?;
            if leaf_nodes[loc].is_some() {
                return Err(format!("Duplicate leaf '{}' in Newick tree", pn.label));
            }
            leaf_nodes[loc] = Some(WorkingNode {
                node_id: loc,
                is_leaf: true,
                label: seqs[loc].name.clone(),
                left: None,
                right: None,
                len_left: 0.0,
                len_right: 0.0,
                local_seq_idx: Some(loc),
                desc_leaves: vec![loc],
            });
            return Ok((loc, bl));
        }

        // Binarize multifurcations left-to-right if >= 3 children (e.g., unrooted basal trifurcation)
        let mut child_ids = Vec::with_capacity(pn.children.len());
        for ch in &pn.children {
            child_ids.push(convert_node(
                ch,
                seqs,
                lower_to_loc,
                leaf_nodes,
                int_nodes,
                any_has_len,
                m,
            )?);
        }
        if child_ids.len() == 1 {
            let (cid, cbl) = child_ids[0];
            return Ok((cid, bl + cbl));
        }
        let mut cur = child_ids[0];
        let total = child_ids.len();
        for (idx, &(rhs_id, rhs_len)) in child_ids.iter().enumerate().skip(1) {
            let is_top = idx + 1 == total;
            let nid = m + int_nodes.len();
            let lbl = if is_top && !pn.label.trim().is_empty() {
                pn.label.trim().to_string()
            } else {
                format!("N{}", int_nodes.len())
            };
            int_nodes.push(WorkingNode {
                node_id: nid,
                is_leaf: false,
                label: lbl,
                left: Some(cur.0),
                right: Some(rhs_id),
                len_left: cur.1,
                len_right: rhs_len,
                local_seq_idx: None,
                desc_leaves: Vec::new(),
            });
            cur = (nid, 0.0);
        }
        Ok((cur.0, bl))
    }

    let (root, _) = convert_node(
        &parsed,
        seqs,
        &lower_to_loc,
        &mut leaf_nodes,
        &mut int_nodes,
        &mut any_has_len,
        m,
    )?;

    let mut nodes = Vec::with_capacity(m + int_nodes.len());
    for (loc, opt) in leaf_nodes.into_iter().enumerate() {
        let nd = opt.ok_or_else(|| {
            format!(
                "Fixed tree is missing component leaf '{}'",
                seqs[loc].name
            )
        })?;
        nodes.push(nd);
    }
    nodes.extend(int_nodes);
    if !any_has_len {
        for nd in &mut nodes {
            if !nd.is_leaf {
                nd.len_left = 0.05;
                nd.len_right = 0.05;
            }
        }
    }
    let _ = fill_desc_leaves(&mut nodes, root);
    Ok(WorkingTree { root, nodes })
}

// -----------------------------------------------------------------------------
// Alphabet & Token Mask Helpers
// -----------------------------------------------------------------------------

fn alphabet_labels(mode: SeqMode, gc: &GeneticCode) -> Vec<String> {
    match mode {
        SeqMode::Dna | SeqMode::Hybrid => NT_CHARS
            .iter()
            .map(|&b| (b as char).to_string())
            .collect(),
        SeqMode::Protein => AA_CHARS
            .iter()
            .map(|&b| (b as char).to_string())
            .collect(),
        SeqMode::Codon => (0..gc.num_sense)
            .map(|s| {
                let tr = gc.sense_to_triplet[s];
                let mut st = String::with_capacity(3);
                st.push(NT_CHARS[(tr >> 4) as usize] as char);
                st.push(NT_CHARS[((tr >> 2) & 3) as usize] as char);
                st.push(NT_CHARS[(tr & 3) as usize] as char);
                st
            })
            .collect(),
    }
}

/// Returns `(is_gap, likelihood_mask)` for a leaf token.
fn encode_token_mask(tok: &[u8], mode: SeqMode, gc: &GeneticCode) -> (bool, Vec<f64>) {
    let k = match mode {
        SeqMode::Dna | SeqMode::Hybrid => 4,
        SeqMode::Protein => 20,
        SeqMode::Codon => gc.num_sense,
    };
    if tok.iter().all(|&b| b == b'-' || b == b'.' || b == b'?') {
        return (true, vec![1.0; k]);
    }
    match mode {
        SeqMode::Dna | SeqMode::Hybrid => {
            if let Some(m) = byte_to_nt_mask(tok[0]) {
                let mut v = vec![0.0; 4];
                for i in 0..4 {
                    if (m & (1 << i)) != 0 {
                        v[i] = 1.0;
                    }
                }
                (false, v)
            } else {
                (false, vec![1.0; 4])
            }
        }
        SeqMode::Protein => {
            if let Some(m) = byte_to_aa_mask(tok[0]) {
                let mut v = vec![0.0; 20];
                for i in 0..20 {
                    if (m & (1 << i)) != 0 {
                        v[i] = 1.0;
                    }
                }
                (false, v)
            } else {
                (false, vec![1.0; 20])
            }
        }
        SeqMode::Codon => {
            if tok.len() < 3 {
                return (true, vec![1.0; k]);
            }
            let m0 = byte_to_nt_mask(tok[0]);
            let m1 = byte_to_nt_mask(tok[1]);
            let m2 = byte_to_nt_mask(tok[2]);
            let (Some(a), Some(b), Some(c)) = (m0, m1, m2) else {
                return (true, vec![1.0; k]);
            };
            let mut v = vec![0.0; k];
            let mut count = 0usize;
            for (s, &tr) in gc.sense_to_triplet.iter().enumerate() {
                let b0 = 1u8 << (tr >> 4);
                let b1 = 1u8 << ((tr >> 2) & 3);
                let b2 = 1u8 << (tr & 3);
                if (a & b0) != 0 && (b & b1) != 0 && (c & b2) != 0 {
                    v[s] = 1.0;
                    count += 1;
                }
            }
            if count == 0 {
                // Stop or invalid codon treated as missing mask
                return (false, vec![1.0; k]);
            }
            (false, v)
        }
    }
}

#[inline]
fn token_step(mode: SeqMode) -> usize {
    if mode == SeqMode::Codon {
        3
    } else {
        1
    }
}

fn estimate_empirical_pi(
    col_masks: &[Vec<(bool, Vec<f64>)>],
    mode: SeqMode,
    gc: &GeneticCode,
) -> Vec<f64> {
    let prior = default_background_pi(mode, gc);
    let k = prior.len();
    let mut counts: Vec<f64> = prior.iter().map(|&p| 2.0 * p).collect();
    for col in col_masks {
        for (is_gap, mask) in col {
            if *is_gap {
                continue;
            }
            let nnz: usize = mask.iter().filter(|&&x| x > 0.0).count();
            if nnz == 1 {
                if let Some(pos) = mask.iter().position(|&x| x > 0.0) {
                    counts[pos] += 1.0;
                }
            } else if nnz > 0 && nnz < k {
                let w = 1.0 / (nnz as f64);
                for (i, &x) in mask.iter().enumerate() {
                    if x > 0.0 {
                        counts[i] += w;
                    }
                }
            }
        }
    }
    let s: f64 = counts.iter().sum();
    for x in &mut counts {
        *x /= s.max(1e-12);
    }
    counts
}

// -----------------------------------------------------------------------------
// Reversible Transition Model Bank & Fast Pattern-Compressed Likelihood
// -----------------------------------------------------------------------------

struct MixtureClassSpec {
    weight: f64,
    pi: Vec<f64>,
    q_or_rates: ModelKernel,
}

enum ModelKernel {
    Generator {
        dim: usize,
        q: Vec<f64>,
        rate_mult: f64,
    },
    TelescopingCodon {
        aa_to_syn_ratio: f64,
        rate_mult: f64,
    },
}

impl ModelKernel {
    fn trans_matrix(&self, branch_len: f64, pi_base: &[f64], gc: &GeneticCode) -> Vec<f64> {
        match self {
            ModelKernel::Generator { dim, q, rate_mult } => {
                matrix_exp_stochastic(q, *dim, branch_len.max(0.0) * *rate_mult)
            }
            ModelKernel::TelescopingCodon {
                aa_to_syn_ratio,
                rate_mult,
            } => {
                let t_aa = branch_len.max(0.0) * *rate_mult;
                let t_syn = t_aa * *aa_to_syn_ratio;
                build_telescoping_codon_matrix(t_aa, t_syn, pi_base, gc)
            }
        }
    }
}

fn build_mixture_classes(
    mode: SeqMode,
    pi_emp: &[f64],
    syn_ratio: f64,
) -> Vec<MixtureClassSpec> {
    match mode {
        SeqMode::Dna | SeqMode::Hybrid => {
            let q = build_purine_pyrimidine_nt_generator(pi_emp);
            DYADIC4_RATES
                .iter()
                .map(|&r| MixtureClassSpec {
                    weight: 0.25,
                    pi: pi_emp.to_vec(),
                    q_or_rates: ModelKernel::Generator {
                        dim: 4,
                        q: q.to_vec(),
                        rate_mult: r,
                    },
                })
                .collect()
        }
        SeqMode::Protein => {
            let (w_ms, pi_ms, q_mats, tot_flux) = build_mechanistic_aa_niche_generators(pi_emp);
            let inv_flux = 1.0 / tot_flux.max(1e-12);
            let mut classes = Vec::with_capacity(32);
            for m in 0..8 {
                for &r in &DYADIC4_RATES {
                    classes.push(MixtureClassSpec {
                        weight: 0.25 * w_ms[m],
                        pi: pi_ms[m].to_vec(),
                        q_or_rates: ModelKernel::Generator {
                            dim: 20,
                            q: q_mats[m].to_vec(),
                            rate_mult: r * inv_flux,
                        },
                    });
                }
            }
            classes
        }
        SeqMode::Codon => DYADIC4_RATES
            .iter()
            .map(|&r| MixtureClassSpec {
                weight: 0.25,
                pi: pi_emp.to_vec(),
                q_or_rates: ModelKernel::TelescopingCodon {
                    aa_to_syn_ratio: syn_ratio,
                    rate_mult: r,
                },
            })
            .collect(),
    }
}

struct CompiledPattern {
    weight: f64,
    leaf_masks: Vec<Vec<f64>>, // [m][k]
}

fn compress_global_patterns(
    col_masks: &[Vec<(bool, Vec<f64>)>],
    scales: &[ColumnScale],
    k: usize,
) -> Vec<CompiledPattern> {
    let mut pat_map: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut patterns: Vec<CompiledPattern> = Vec::new();
    let default_ones = vec![1.0; k];
    for (c_idx, &sc) in scales.iter().enumerate() {
        if sc != ColumnScale::GlobalFine {
            continue;
        }
        let col = &col_masks[c_idx];
        let mut has_data = false;
        let mut key = Vec::with_capacity(col.len() * 4);
        for (is_gap, mask) in col {
            if !*is_gap {
                has_data = true;
            }
            let mut bits = 0u64;
            for (i, &v) in mask.iter().enumerate() {
                if v > 0.0 && i < 64 {
                    bits |= 1u64 << i;
                }
            }
            key.extend_from_slice(&bits.to_le_bytes());
        }
        if !has_data {
            continue;
        }
        if let Some(&pidx) = pat_map.get(&key) {
            patterns[pidx].weight += 1.0;
        } else {
            let leaf_masks = col
                .iter()
                .map(|(is_gap, m)| if *is_gap { default_ones.clone() } else { m.clone() })
                .collect();
            pat_map.insert(key, patterns.len());
            patterns.push(CompiledPattern {
                weight: 1.0,
                leaf_masks,
            });
        }
    }
    patterns
}

struct SubtreeMessages {
    /// Postorder down likelihoods: `[node_id][state]` normalized to sum = 1.
    down: Vec<Vec<f64>>,
    /// Log marginal likelihood `ln P(X_pat | subtree_root, class)`.
    ln_like: f64,
}

fn eval_subtree_down(
    tree: &WorkingTree,
    subtree_root: usize,
    leaf_masks: &[Vec<f64>],
    edge_mats_left: &[Vec<f64>],
    edge_mats_right: &[Vec<f64>],
    pi: &[f64],
    k: usize,
) -> SubtreeMessages {
    let n_nodes = tree.nodes.len();
    let mut down = vec![vec![0.0; k]; n_nodes];
    let mut log_scales = vec![0.0f64; n_nodes];

    fn rec(
        u: usize,
        tree: &WorkingTree,
        leaf_masks: &[Vec<f64>],
        edge_mats_left: &[Vec<f64>],
        edge_mats_right: &[Vec<f64>],
        down: &mut [Vec<f64>],
        log_scales: &mut [f64],
        k: usize,
    ) {
        let nd = &tree.nodes[u];
        if nd.is_leaf {
            let loc = nd.local_seq_idx.unwrap();
            let msk = &leaf_masks[loc];
            let s: f64 = msk.iter().sum();
            let inv = if s > 0.0 { 1.0 / s } else { 1.0 };
            for i in 0..k {
                down[u][i] = msk[i] * inv;
            }
            log_scales[u] = if s > 0.0 { s.ln() } else { -1e9 };
            return;
        }
        let l = nd.left.unwrap();
        let r = nd.right.unwrap();
        rec(l, tree, leaf_masks, edge_mats_left, edge_mats_right, down, log_scales, k);
        rec(r, tree, leaf_masks, edge_mats_left, edge_mats_right, down, log_scales, k);

        let pl = &edge_mats_left[u];
        let pr = &edge_mats_right[u];
        let mut max_v = 0.0f64;
        for a in 0..k {
            let mut sum_l = 0.0f64;
            let mut sum_r = 0.0f64;
            let row_l = &pl[a * k..(a + 1) * k];
            let row_r = &pr[a * k..(a + 1) * k];
            for b in 0..k {
                sum_l += row_l[b] * down[l][b];
                sum_r += row_r[b] * down[r][b];
            }
            let prod = sum_l * sum_r;
            down[u][a] = prod;
            if prod > max_v {
                max_v = prod;
            }
        }
        let mut s = 0.0f64;
        if max_v > 0.0 {
            let inv = 1.0 / max_v;
            for a in 0..k {
                down[u][a] *= inv;
                s += down[u][a];
            }
            let inv_s = 1.0 / s.max(1e-300);
            for a in 0..k {
                down[u][a] *= inv_s;
            }
            log_scales[u] = log_scales[l] + log_scales[r] + (max_v * s).ln();
        } else {
            for a in 0..k {
                down[u][a] = 1.0 / (k as f64);
            }
            log_scales[u] = -1e9;
        }
    }

    rec(
        subtree_root,
        tree,
        leaf_masks,
        edge_mats_left,
        edge_mats_right,
        &mut down,
        &mut log_scales,
        k,
    );

    let mut root_dot = 0.0f64;
    for a in 0..k {
        root_dot += pi[a] * down[subtree_root][a];
    }
    let ln_like = if root_dot > 0.0 {
        log_scales[subtree_root] + root_dot.ln()
    } else {
        -1e9
    };

    SubtreeMessages {
        down,
        ln_like,
    }
}

fn eval_subtree_up_and_posteriors(
    tree: &WorkingTree,
    subtree_root: usize,
    edge_mats_left: &[Vec<f64>],
    edge_mats_right: &[Vec<f64>],
    pi: &[f64],
    down: &[Vec<f64>],
    k: usize,
) -> Vec<Vec<f64>> {
    let n_nodes = tree.nodes.len();
    let mut up = vec![vec![0.0; k]; n_nodes];
    up[subtree_root].copy_from_slice(pi);

    fn rec_up(
        u: usize,
        tree: &WorkingTree,
        edge_mats_left: &[Vec<f64>],
        edge_mats_right: &[Vec<f64>],
        down: &[Vec<f64>],
        up: &mut [Vec<f64>],
        k: usize,
    ) {
        let nd = &tree.nodes[u];
        if nd.is_leaf {
            return;
        }
        let l = nd.left.unwrap();
        let r = nd.right.unwrap();
        let pl = &edge_mats_left[u];
        let pr = &edge_mats_right[u];

        // Sibling conditional messages at parent `u`
        let mut msg_l = vec![0.0; k];
        let mut msg_r = vec![0.0; k];
        for a in 0..k {
            let row_l = &pl[a * k..(a + 1) * k];
            let row_r = &pr[a * k..(a + 1) * k];
            let mut sl = 0.0f64;
            let mut sr = 0.0f64;
            for b in 0..k {
                sl += row_l[b] * down[l][b];
                sr += row_r[b] * down[r][b];
            }
            msg_l[a] = sl;
            msg_r[a] = sr;
        }

        // Propagate to left child `l`: up[l][b] \propto \sum_a up[u][a] * msg_r[a] * P_l(a -> b)
        let mut up_l_sum = 0.0f64;
        let mut env_for_l = vec![0.0; k];
        for a in 0..k {
            env_for_l[a] = up[u][a] * msg_r[a];
        }
        for b in 0..k {
            let mut acc = 0.0f64;
            for a in 0..k {
                acc += env_for_l[a] * pl[a * k + b];
            }
            up[l][b] = acc;
            up_l_sum += acc;
        }
        if up_l_sum > 0.0 {
            let inv = 1.0 / up_l_sum;
            for v in &mut up[l] {
                *v *= inv;
            }
        } else {
            for v in &mut up[l] {
                *v = 1.0 / (k as f64);
            }
        }

        // Propagate to right child `r`
        let mut up_r_sum = 0.0f64;
        let mut env_for_r = vec![0.0; k];
        for a in 0..k {
            env_for_r[a] = up[u][a] * msg_l[a];
        }
        for b in 0..k {
            let mut acc = 0.0f64;
            for a in 0..k {
                acc += env_for_r[a] * pr[a * k + b];
            }
            up[r][b] = acc;
            up_r_sum += acc;
        }
        if up_r_sum > 0.0 {
            let inv = 1.0 / up_r_sum;
            for v in &mut up[r] {
                *v *= inv;
            }
        } else {
            for v in &mut up[r] {
                *v = 1.0 / (k as f64);
            }
        }

        rec_up(l, tree, edge_mats_left, edge_mats_right, down, up, k);
        rec_up(r, tree, edge_mats_left, edge_mats_right, down, up, k);
    }

    rec_up(
        subtree_root,
        tree,
        edge_mats_left,
        edge_mats_right,
        down,
        &mut up,
        k,
    );

    // Combine marginal posteriors post[u][a] \propto up[u][a] * down[u][a]
    let mut post = vec![vec![0.0; k]; n_nodes];
    fn fill_post(
        u: usize,
        tree: &WorkingTree,
        down: &[Vec<f64>],
        up: &[Vec<f64>],
        post: &mut [Vec<f64>],
        k: usize,
    ) {
        let nd = &tree.nodes[u];
        if nd.is_leaf {
            return;
        }
        let mut s = 0.0f64;
        for a in 0..k {
            let p = up[u][a] * down[u][a];
            post[u][a] = p;
            s += p;
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for a in 0..k {
                post[u][a] *= inv;
            }
        } else {
            for a in 0..k {
                post[u][a] = 1.0 / (k as f64);
            }
        }
        fill_post(nd.left.unwrap(), tree, down, up, post, k);
        fill_post(nd.right.unwrap(), tree, down, up, post, k);
    }
    fill_post(subtree_root, tree, down, &up, &mut post, k);
    post
}

fn eval_patterns_log_likelihood(
    tree: &WorkingTree,
    patterns: &[CompiledPattern],
    classes: &[MixtureClassSpec],
    pi_emp: &[f64],
    gc: &GeneticCode,
    k: usize,
) -> f64 {
    if patterns.is_empty() {
        return 0.0;
    }
    let n_nodes = tree.nodes.len();
    let n_cls = classes.len();
    // Precompute branch matrices [cls][node] for this tree
    let class_mats: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = classes
        .par_iter()
        .map(|cls| {
            let mut ml = vec![Vec::new(); n_nodes];
            let mut mr = vec![Vec::new(); n_nodes];
            for (u, nd) in tree.nodes.iter().enumerate() {
                if !nd.is_leaf {
                    ml[u] = cls.q_or_rates.trans_matrix(nd.len_left, pi_emp, gc);
                    mr[u] = cls.q_or_rates.trans_matrix(nd.len_right, pi_emp, gc);
                }
            }
            (ml, mr)
        })
        .collect();

    patterns
        .par_iter()
        .map(|pat| {
            let mut cls_lns = Vec::with_capacity(n_cls);
            let mut max_v = f64::NEG_INFINITY;
            for (c_idx, cls) in classes.iter().enumerate() {
                let res = eval_subtree_down(
                    tree,
                    tree.root,
                    &pat.leaf_masks,
                    &class_mats[c_idx].0,
                    &class_mats[c_idx].1,
                    &cls.pi,
                    k,
                );
                let v = cls.weight.max(1e-300).ln() + res.ln_like;
                if v > max_v {
                    max_v = v;
                }
                cls_lns.push(v);
            }
            let sum_exp: f64 = cls_lns.iter().map(|&v| (v - max_v).exp()).sum();
            pat.weight * (max_v + sum_exp.max(1e-300).ln())
        })
        .sum()
}

fn optimize_branch_lengths_ml(
    tree: &mut WorkingTree,
    patterns: &[CompiledPattern],
    mode: SeqMode,
    pi_emp: &[f64],
    syn_ratio: &mut f64,
    gc: &GeneticCode,
) -> f64 {
    let k = pi_emp.len();
    if patterns.is_empty() {
        return 0.0;
    }

    // Golden-section 1D maximizer over [lo, hi]
    let golden_max = |lo_init: f64, hi_init: f64, iters: usize, eval: &dyn Fn(f64) -> f64| -> (f64, f64) {
        const INV_PHI: f64 = 0.6180339887498949;
        let mut a = lo_init;
        let mut b = hi_init;
        let mut c = b - INV_PHI * (b - a);
        let mut d = a + INV_PHI * (b - a);
        let mut fc = eval(c);
        let mut fd = eval(d);
        for _ in 0..iters {
            if fc < fd {
                a = c;
                c = d;
                fc = fd;
                d = a + INV_PHI * (b - a);
                fd = eval(d);
            } else {
                b = d;
                d = c;
                fd = fc;
                c = b - INV_PHI * (b - a);
                fc = eval(c);
            }
        }
        let mid = 0.5 * (a + b);
        let fmid = eval(mid);
        if fc >= fd && fc >= fmid {
            (c, fc)
        } else if fd >= fc && fd >= fmid {
            (d, fd)
        } else {
            (mid, fmid)
        }
    };

    let internal_ids: Vec<usize> = tree
        .nodes
        .iter()
        .filter(|nd| !nd.is_leaf)
        .map(|nd| nd.node_id)
        .collect();

    // Global synonymous-to-AA ratio optimization in Codon mode
    if mode == SeqMode::Codon {
        let (best_sr, _) = golden_max(0.25, 10.0, 12, &|sr| {
            let cls = build_mixture_classes(mode, pi_emp, sr);
            eval_patterns_log_likelihood(tree, patterns, &cls, pi_emp, gc, k)
        });
        *syn_ratio = best_sr;
    }

    let classes = build_mixture_classes(mode, pi_emp, *syn_ratio);
    let n_cls = classes.len();
    let n_nodes = tree.nodes.len();

    // Two coordinate-ascent passes over all tree edges using cached Inside/Outside endpoint messages
    for _pass in 0..2 {
        // Compute current class matrices + down + up for every pattern in parallel!
        let mut ml_all = vec![vec![Vec::new(); n_nodes]; n_cls];
        let mut mr_all = vec![vec![Vec::new(); n_nodes]; n_cls];
        for c_idx in 0..n_cls {
            for (u, nd) in tree.nodes.iter().enumerate() {
                if !nd.is_leaf {
                    ml_all[c_idx][u] = classes[c_idx].q_or_rates.trans_matrix(nd.len_left, pi_emp, gc);
                    mr_all[c_idx][u] = classes[c_idx].q_or_rates.trans_matrix(nd.len_right, pi_emp, gc);
                }
            }
        }

        for &u in &internal_ids {
            for is_left in [true, false] {
                let child = if is_left {
                    tree.nodes[u].left.unwrap()
                } else {
                    tree.nodes[u].right.unwrap()
                };
                let sib = if is_left {
                    tree.nodes[u].right.unwrap()
                } else {
                    tree.nodes[u].left.unwrap()
                };
                let p_sib_ref = if is_left { &mr_all } else { &ml_all };

                // Cache `(env_parent[pat][cls][k], down_child[pat][cls][k], base_offset[pat][cls])`
                // Note: updating ONLY edge (u -> child) changes nothing about `down[child]` or `env_parent`!
                let edge_pat_data: Vec<Vec<(Vec<f64>, Vec<f64>, f64)>> = patterns
                    .par_iter()
                    .map(|pat| {
                        let mut per_cls = Vec::with_capacity(n_cls);
                        for c_idx in 0..n_cls {
                            let down_res = eval_subtree_down(
                                tree,
                                tree.root,
                                &pat.leaf_masks,
                                &ml_all[c_idx],
                                &mr_all[c_idx],
                                &classes[c_idx].pi,
                                k,
                            );
                            // Need up[u] cleanly
                            let mut up = vec![vec![0.0; k]; n_nodes];
                            up[tree.root].copy_from_slice(&classes[c_idx].pi);
                            // Lightweight top-down fill down to u (or full subtree up)
                            fn fill_up_to(
                                cur: usize,
                                target: usize,
                                tree: &WorkingTree,
                                ml: &[Vec<f64>],
                                mr: &[Vec<f64>],
                                down: &[Vec<f64>],
                                up: &mut [Vec<f64>],
                                k: usize,
                            ) -> bool {
                                if cur == target {
                                    return true;
                                }
                                let nd = &tree.nodes[cur];
                                if nd.is_leaf {
                                    return false;
                                }
                                let l = nd.left.unwrap();
                                let r = nd.right.unwrap();
                                let in_l = tree.nodes[l].desc_leaves.contains(
                                    &tree.nodes[target].desc_leaves[0],
                                );
                                let (next_c, other_c, p_next, p_other) = if in_l {
                                    (l, r, &ml[cur], &mr[cur])
                                } else {
                                    (r, l, &mr[cur], &ml[cur])
                                };
                                let mut s_up = 0.0f64;
                                let mut env = vec![0.0; k];
                                for a in 0..k {
                                    let row_o = &p_other[a * k..(a + 1) * k];
                                    let mut msg_o = 0.0f64;
                                    for b in 0..k {
                                        msg_o += row_o[b] * down[other_c][b];
                                    }
                                    env[a] = up[cur][a] * msg_o;
                                }
                                for b in 0..k {
                                    let mut acc = 0.0f64;
                                    for a in 0..k {
                                        acc += env[a] * p_next[a * k + b];
                                    }
                                    up[next_c][b] = acc;
                                    s_up += acc;
                                }
                                if s_up > 0.0 {
                                    let inv = 1.0 / s_up;
                                    for v in &mut up[next_c] {
                                        *v *= inv;
                                    }
                                }
                                fill_up_to(next_c, target, tree, ml, mr, down, up, k)
                            }
                            let _ = fill_up_to(
                                tree.root,
                                u,
                                tree,
                                &ml_all[c_idx],
                                &mr_all[c_idx],
                                &down_res.down,
                                &mut up,
                                k,
                            );

                            // env_u[a] = up[u][a] * (P_sib * down[sib])[a]
                            let psib = &p_sib_ref[c_idx][u];
                            let mut env_u = vec![0.0f64; k];
                            let mut env_sum = 0.0f64;
                            for a in 0..k {
                                let row_s = &psib[a * k..(a + 1) * k];
                                let mut ms = 0.0f64;
                                for b in 0..k {
                                    ms += row_s[b] * down_res.down[sib][b];
                                }
                                env_u[a] = up[u][a] * ms;
                                env_sum += env_u[a];
                            }
                            if env_sum > 0.0 {
                                let inv = 1.0 / env_sum;
                                for v in &mut env_u {
                                    *v *= inv;
                                }
                            }
                            let ln_cls_w = classes[c_idx].weight.max(1e-300).ln();
                            // Exact branch-length-invariant scalar offset relative to current matrix
                            let mut cur_dot = 0.0f64;
                            let p_cur = if is_left {
                                &ml_all[c_idx][u]
                            } else {
                                &mr_all[c_idx][u]
                            };
                            for a in 0..k {
                                let mut s_y = 0.0f64;
                                let row = &p_cur[a * k..(a + 1) * k];
                                for b in 0..k {
                                    s_y += row[b] * down_res.down[child][b];
                                }
                                cur_dot += env_u[a] * s_y;
                            }
                            let offset = ln_cls_w + down_res.ln_like - cur_dot.max(1e-300).ln();
                            per_cls.push((env_u, down_res.down[child].clone(), offset));
                        }
                        per_cls
                    })
                    .collect();

                let cur_t = if is_left {
                    tree.nodes[u].len_left
                } else {
                    tree.nodes[u].len_right
                };
                let lo = 1e-5;
                let hi = (cur_t * 6.0).clamp(0.4, 5.0);

                let (best_t, _) = golden_max(lo, hi, 14, &|cand_t| {
                    let cand_mats: Vec<Vec<f64>> = (0..n_cls)
                        .map(|c_idx| classes[c_idx].q_or_rates.trans_matrix(cand_t, pi_emp, gc))
                        .collect();
                    let ll: f64 = edge_pat_data
                        .par_iter()
                        .zip(patterns.par_iter())
                        .map(|(per_cls, pat)| {
                            let mut vals = Vec::with_capacity(n_cls);
                            let mut max_v = f64::NEG_INFINITY;
                            for c_idx in 0..n_cls {
                                let (ref env_u, ref d_c, offset) = per_cls[c_idx];
                                let pm = &cand_mats[c_idx];
                                let mut dot = 0.0f64;
                                for a in 0..k {
                                    let mut s_y = 0.0f64;
                                    let row = &pm[a * k..(a + 1) * k];
                                    for b in 0..k {
                                        s_y += row[b] * d_c[b];
                                    }
                                    dot += env_u[a] * s_y;
                                }
                                let v = offset + dot.max(1e-300).ln();
                                if v > max_v {
                                    max_v = v;
                                }
                                vals.push(v);
                            }
                            let s_exp: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
                            pat.weight * (max_v + s_exp.max(1e-300).ln())
                        })
                        .sum();
                    ll
                });

                if is_left {
                    tree.nodes[u].len_left = best_t;
                    for c_idx in 0..n_cls {
                        ml_all[c_idx][u] = classes[c_idx].q_or_rates.trans_matrix(best_t, pi_emp, gc);
                    }
                } else {
                    tree.nodes[u].len_right = best_t;
                    for c_idx in 0..n_cls {
                        mr_all[c_idx][u] = classes[c_idx].q_or_rates.trans_matrix(best_t, pi_emp, gc);
                    }
                }
            }
        }
    }

    if mode == SeqMode::Codon {
        let (best_sr, _) = golden_max(0.25, 10.0, 10, &|sr| {
            let cls = build_mixture_classes(mode, pi_emp, sr);
            eval_patterns_log_likelihood(tree, patterns, &cls, pi_emp, gc, k)
        });
        *syn_ratio = best_sr;
    }

    let final_classes = build_mixture_classes(mode, pi_emp, *syn_ratio);
    eval_patterns_log_likelihood(tree, patterns, &final_classes, pi_emp, gc, k)
}

// -----------------------------------------------------------------------------
// Main Scale-Aware Ancestral Reconstruction Entrypoint
// -----------------------------------------------------------------------------

pub fn reconstruct_ancestors(
    arch: &HierarchicalArchive,
    opts: &AncestorsOptions,
) -> Result<Vec<ComponentAncestorsReport>, String> {
    let gc = if arch.mito_tga_trp {
        GeneticCode::mitochondrial_tga_trp()
    } else {
        GeneticCode::standard()
    };
    let step = token_step(arch.mode);
    let syms = alphabet_labels(arch.mode, &gc);
    let k = syms.len();
    let gap_tok = if arch.mode == SeqMode::Codon { "---" } else { "-" };
    let miss_tok = if arch.mode == SeqMode::Codon { "..." } else { "." };

    let mut reports = Vec::new();
    for comp in &arch.components {
        if let Some(target_cid) = opts.component_id {
            if comp.comp_id != target_cid {
                continue;
            }
        }
        let m = comp.seq_ids.len();
        if m < 2 || comp.num_columns == 0 {
            continue;
        }

        let seq_map: HashMap<usize, &ArchSeq> =
            arch.seqs.iter().map(|s| (s.seq_id, s)).collect();
        let comp_seqs: Vec<&ArchSeq> = comp.seq_ids.iter().map(|id| seq_map[id]).collect();

        // 1. Build original archive descendant sets so CladeLocalFine owners remap cleanly onto any --tree
        let orig_tree = build_working_tree_from_archive(comp, &comp_seqs);
        let mut tree = if let Some(ref nwk) = opts.fixed_tree_newick {
            parse_fixed_working_tree(nwk, &comp_seqs)?
        } else {
            orig_tree.clone()
        };

        // Map original clade leaf sets -> new tree MRCA node ID
        let mut orig_owner_to_new_owner: HashMap<usize, usize> = HashMap::new();
        for blk in &comp.blocks {
            if blk.scale == ColumnScale::CladeLocalFine {
                orig_owner_to_new_owner
                    .entry(blk.owner_node_id)
                    .or_insert_with(|| {
                        let target_leaves = &orig_tree.nodes[blk.owner_node_id].desc_leaves;
                        // Find smallest node in `tree` containing all `target_leaves`
                        let mut best_u = tree.root;
                        let mut best_sz = usize::MAX;
                        for nd in &tree.nodes {
                            if nd.desc_leaves.len() >= target_leaves.len()
                                && nd.desc_leaves.len() < best_sz
                                && target_leaves
                                    .iter()
                                    .all(|l| nd.desc_leaves.binary_search(l).is_ok())
                            {
                                best_u = nd.node_id;
                                best_sz = nd.desc_leaves.len();
                            }
                        }
                        best_u
                    });
            }
        }

        // 2. Materialize per-column leaf observation masks & scale metadata
        let mut col_masks: Vec<Vec<(bool, Vec<f64>)>> = Vec::with_capacity(comp.num_columns);
        let mut col_scales: Vec<ColumnScale> = Vec::with_capacity(comp.num_columns);
        let mut col_owners: Vec<usize> = Vec::with_capacity(comp.num_columns);

        let mut present_start: Vec<Option<(usize, usize)>> = vec![None; m];
        for blk in &comp.blocks {
            present_start.fill(None);
            for seg in &blk.segments {
                present_start[seg.local_seq_idx] = Some((seg.seq_id, seg.start_pos));
            }
            let mapped_owner = match blk.scale {
                ColumnScale::GlobalFine => tree.root,
                ColumnScale::CladeLocalFine => {
                    *orig_owner_to_new_owner.get(&blk.owner_node_id).unwrap_or(&tree.root)
                }
                ColumnScale::LineagePrivate => blk.owner_node_id,
            };
            for off in 0..blk.col_len {
                let mut col = Vec::with_capacity(m);
                for t in 0..m {
                    if let Some((sid, st)) = present_start[t] {
                        let raw = &seq_map[&sid].raw_seq.as_bytes();
                        let a = (st + off) * step;
                        col.push(encode_token_mask(&raw[a..a + step], arch.mode, &gc));
                    } else {
                        col.push((true, vec![1.0; k]));
                    }
                }
                col_masks.push(col);
                col_scales.push(blk.scale);
                col_owners.push(mapped_owner);
            }
        }

        // 3. Empirical frequencies & ML branch-length refinement over GlobalFine cores
        let pi_emp = estimate_empirical_pi(&col_masks, arch.mode, &gc);
        let mut syn_ratio = 2.0f64;
        let global_patterns = compress_global_patterns(&col_masks, &col_scales, k);

        let log_likelihood = if opts.optimize_branch_lengths && !global_patterns.is_empty() {
            optimize_branch_lengths_ml(
                &mut tree,
                &global_patterns,
                arch.mode,
                &pi_emp,
                &mut syn_ratio,
                &gc,
            )
        } else {
            let classes = build_mixture_classes(arch.mode, &pi_emp, syn_ratio);
            eval_patterns_log_likelihood(&tree, &global_patterns, &classes, &pi_emp, &gc, k)
        };

        let classes = build_mixture_classes(arch.mode, &pi_emp, syn_ratio);
        let n_cls = classes.len();
        let n_nodes = tree.nodes.len();
        let internal_nodes: Vec<usize> = tree
            .nodes
            .iter()
            .filter(|nd| !nd.is_leaf)
            .map(|nd| nd.node_id)
            .collect();

        // Precompute class branch transition matrices once on refined tree
        let class_mats: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = classes
            .par_iter()
            .map(|cls| {
                let mut ml = vec![Vec::new(); n_nodes];
                let mut mr = vec![Vec::new(); n_nodes];
                for (u, nd) in tree.nodes.iter().enumerate() {
                    if !nd.is_leaf {
                        ml[u] = cls.q_or_rates.trans_matrix(nd.len_left, &pi_emp, &gc);
                        mr[u] = cls.q_or_rates.trans_matrix(nd.len_right, &pi_emp, &gc);
                    }
                }
                (ml, mr)
            })
            .collect();

        // Map subtree membership: `in_subtree[owner][u]`
        let mut in_subtree = vec![vec![false; n_nodes]; n_nodes];
        for owner in 0..n_nodes {
            fn mark(u: usize, out: &mut [bool], tree: &WorkingTree) {
                out[u] = true;
                if let Some(l) = tree.nodes[u].left {
                    mark(l, out, tree);
                }
                if let Some(r) = tree.nodes[u].right {
                    mark(r, out, tree);
                }
            }
            mark(owner, &mut in_subtree[owner], &tree);
        }

        // 4. Parallel per-column exact mixture Inside-Outside ASR
        let col_results: Vec<Vec<AncestralSiteProfile>> = (0..comp.num_columns)
            .into_par_iter()
            .map(|c_idx| {
                let sc = col_scales[c_idx];
                let owner = col_owners[c_idx];
                if sc == ColumnScale::LineagePrivate {
                    return internal_nodes
                        .iter()
                        .map(|_| AncestralSiteProfile {
                            col_index: c_idx,
                            scale: sc,
                            present: false,
                            is_gap: false,
                            map_state: miss_tok.to_string(),
                            map_posterior: 0.0,
                            entropy_bits: 0.0,
                            probs: Vec::new(),
                        })
                        .collect();
                }

                let col = &col_masks[c_idx];
                // Compute Fitch non-gap presence within owning subtree
                let mut fitch_present = vec![false; n_nodes];
                fn fill_fitch(
                    u: usize,
                    tree: &WorkingTree,
                    col: &[(bool, Vec<f64>)],
                    fitch_present: &mut [bool],
                ) -> (bool, bool) {
                    let nd = &tree.nodes[u];
                    if nd.is_leaf {
                        let p = !col[nd.local_seq_idx.unwrap()].0;
                        fitch_present[u] = p;
                        return (p, !p);
                    }
                    let (lp, lg) = fill_fitch(nd.left.unwrap(), tree, col, fitch_present);
                    let (rp, rg) = fill_fitch(nd.right.unwrap(), tree, col, fitch_present);
                    let can_p = (lp && rp) || ((lp || rp) && !(lg && rg));
                    let can_g = (lg && rg) || ((lg || rg) && !(lp && rp));
                    let p_here = if can_p && !can_g {
                        true
                    } else if can_g && !can_p {
                        false
                    } else {
                        // Ambiguous at subtree root / tie -> present if both have support or present beats gap
                        lp || rp
                    };
                    fitch_present[u] = p_here;
                    (can_p, can_g)
                }
                let _ = fill_fitch(owner, &tree, col, &mut fitch_present);

                let ones = vec![1.0; k];
                let leaf_masks: Vec<Vec<f64>> = col
                    .iter()
                    .map(|(is_gap, msk)| if *is_gap { ones.clone() } else { msk.clone() })
                    .collect();

                // Evaluate all mixture classes on subtree rooted at `owner`
                let mut cls_downs = Vec::with_capacity(n_cls);
                let mut cls_lns = Vec::with_capacity(n_cls);
                let mut max_ln = f64::NEG_INFINITY;
                for c in 0..n_cls {
                    let d_res = eval_subtree_down(
                        &tree,
                        owner,
                        &leaf_masks,
                        &class_mats[c].0,
                        &class_mats[c].1,
                        &classes[c].pi,
                        k,
                    );
                    let v = classes[c].weight.max(1e-300).ln() + d_res.ln_like;
                    if v > max_ln {
                        max_ln = v;
                    }
                    cls_lns.push(v);
                    cls_downs.push(d_res);
                }

                // Class posterior P(class = c | X_c)
                let mut cls_post = vec![0.0f64; n_cls];
                let mut sum_exp = 0.0f64;
                for c in 0..n_cls {
                    let e = (cls_lns[c] - max_ln).exp();
                    cls_post[c] = e;
                    sum_exp += e;
                }
                let inv_se = 1.0 / sum_exp.max(1e-300);
                for v in &mut cls_post {
                    *v *= inv_se;
                }

                // Accumulate marginal node posteriors across classes weighted by P(class = c | X_c)
                let mut node_marg = vec![vec![0.0f64; k]; n_nodes];
                for c in 0..n_cls {
                    if cls_post[c] < 1e-9 {
                        continue;
                    }
                    let node_posts = eval_subtree_up_and_posteriors(
                        &tree,
                        owner,
                        &class_mats[c].0,
                        &class_mats[c].1,
                        &classes[c].pi,
                        &cls_downs[c].down,
                        k,
                    );
                    let w = cls_post[c];
                    for &u in &internal_nodes {
                        if in_subtree[owner][u] && fitch_present[u] {
                            for a in 0..k {
                                node_marg[u][a] += w * node_posts[u][a];
                            }
                        }
                    }
                }

                internal_nodes
                    .iter()
                    .map(|&u| {
                        if !in_subtree[owner][u] {
                            return AncestralSiteProfile {
                                col_index: c_idx,
                                scale: sc,
                                present: false,
                                is_gap: false,
                                map_state: miss_tok.to_string(),
                                map_posterior: 0.0,
                                entropy_bits: 0.0,
                                probs: Vec::new(),
                            };
                        }
                        if !fitch_present[u] {
                            return AncestralSiteProfile {
                                col_index: c_idx,
                                scale: sc,
                                present: true,
                                is_gap: true,
                                map_state: gap_tok.to_string(),
                                map_posterior: 1.0,
                                entropy_bits: 0.0,
                                probs: Vec::new(),
                            };
                        }
                        let dist = &mut node_marg[u];
                        let s: f64 = dist.iter().sum();
                        let inv = if s > 0.0 { 1.0 / s } else { 1.0 };
                        let mut best_a = 0usize;
                        let mut best_p = -1.0f64;
                        let mut h_bits = 0.0f64;
                        let mut probs_f32 = Vec::with_capacity(k);
                        for (a, val) in dist.iter_mut().enumerate() {
                            *val *= inv;
                            let p = *val;
                            if p > best_p {
                                best_p = p;
                                best_a = a;
                            }
                            if p > 1e-15 {
                                h_bits -= p * p.log2();
                            }
                            probs_f32.push(p as f32);
                        }
                        AncestralSiteProfile {
                            col_index: c_idx,
                            scale: sc,
                            present: true,
                            is_gap: false,
                            map_state: syms[best_a].clone(),
                            map_posterior: best_p.clamp(0.0, 1.0),
                            entropy_bits: h_bits.max(0.0),
                            probs: probs_f32,
                        }
                    })
                    .collect()
            })
            .collect();

        // 5. Transpose into per-node AncestralNodeReport
        let mut node_reports = Vec::with_capacity(internal_nodes.len());
        for (idx_in_internal, &u) in internal_nodes.iter().enumerate() {
            let mut sites = Vec::with_capacity(comp.num_columns);
            let mut map_seq = String::with_capacity(comp.num_columns * step);
            let mut map_core = String::with_capacity(comp.num_global_fine_cols * step);
            let mut sum_p = 0.0f64;
            let mut sum_h = 0.0f64;
            let mut n_pres = 0usize;

            for c_idx in 0..comp.num_columns {
                let sp = &col_results[c_idx][idx_in_internal];
                map_seq.push_str(&sp.map_state);
                if sp.scale == ColumnScale::GlobalFine {
                    map_core.push_str(&sp.map_state);
                }
                if sp.present && !sp.is_gap {
                    sum_p += sp.map_posterior;
                    sum_h += sp.entropy_bits;
                    n_pres += 1;
                }
                sites.push(sp.clone());
            }

            let desc_leaves: Vec<String> = tree.nodes[u]
                .desc_leaves
                .iter()
                .map(|&loc| comp_seqs[loc].name.clone())
                .collect();

            node_reports.push(AncestralNodeReport {
                node_id: u,
                label: tree.nodes[u].label.clone(),
                descendant_leaves: desc_leaves,
                map_sequence: map_seq,
                map_sequence_global_core: map_core,
                mean_map_posterior: if n_pres > 0 { sum_p / (n_pres as f64) } else { 0.0 },
                mean_entropy_bits: if n_pres > 0 { sum_h / (n_pres as f64) } else { 0.0 },
                num_present_cols: n_pres,
                sites,
            });
        }

        // 6. Ancestral Horizon Bubble compositional profiles
        let mut bubble_profiles = Vec::with_capacity(comp.horizon_bubbles.len());
        for (bidx, hb) in comp.horizon_bubbles.iter().enumerate() {
            let summarize_ivs = |ivs: &[(usize, usize, usize)]| -> (f64, f64, f64) {
                if ivs.is_empty() {
                    return (0.0, 0.0, 0.0);
                }
                let mut sum_len = 0.0f64;
                let mut sum_hydro = 0.0f64;
                let mut sum_chg = 0.0f64;
                let mut n_res = 0usize;
                for &(loc, st, ln) in ivs {
                    sum_len += ln as f64;
                    let raw = comp_seqs[loc].raw_seq.as_bytes();
                    let lo = (st * step).min(raw.len());
                    let hi = ((st + ln) * step).min(raw.len());
                    let slice = &raw[lo..hi];
                    if arch.mode == SeqMode::Protein {
                        for &b in slice {
                            if let Some(m) = byte_to_aa_mask(b) {
                                if m.count_ones() == 1 {
                                    let aa = m.trailing_zeros() as usize;
                                    sum_hydro += AA_PROPERTIES[aa][0];
                                    sum_chg += AA_PROPERTIES[aa][2];
                                    n_res += 1;
                                }
                            }
                        }
                    } else if arch.mode == SeqMode::Codon {
                        for chunk in slice.chunks_exact(3) {
                            if let (Some(m0), Some(m1), Some(m2)) = (
                                byte_to_nt_mask(chunk[0]),
                                byte_to_nt_mask(chunk[1]),
                                byte_to_nt_mask(chunk[2]),
                            ) {
                                if m0.count_ones() == 1
                                    && m1.count_ones() == 1
                                    && m2.count_ones() == 1
                                {
                                    let tr = ((m0.trailing_zeros() << 4)
                                        | (m1.trailing_zeros() << 2)
                                        | m2.trailing_zeros())
                                        as usize;
                                    if let Some(s) = gc.triplet_to_sense[tr] {
                                        let aa = gc.sense_to_aa[s as usize] as usize;
                                        sum_hydro += AA_PROPERTIES[aa][0];
                                        sum_chg += AA_PROPERTIES[aa][2];
                                        n_res += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                let n = ivs.len() as f64;
                let denom = (n_res.max(1)) as f64;
                (sum_len / n, sum_hydro / denom, sum_chg / denom)
            };

            let (l_len, l_hyd, l_chg) = summarize_ivs(&hb.left_intervals);
            let (r_len, r_hyd, r_chg) = summarize_ivs(&hb.right_intervals);
            bubble_profiles.push(AncestralBubbleProfile {
                bubble_idx: bidx,
                split_node_id: hb.split_node_id,
                split_label: orig_tree.nodes[hb.split_node_id].label.clone(),
                left_clade_size: hb.left_clade_size,
                right_clade_size: hb.right_clade_size,
                left_mean_len: l_len,
                right_mean_len: r_len,
                left_mean_hydro: l_hyd,
                right_mean_hydro: r_hyd,
                left_mean_charge: l_chg,
                right_mean_charge: r_chg,
                dominant_biophys_class: hb.dominant_biophys_class.clone(),
                macro_biophys_gain_nats: hb.macro_biophys_gain_nats,
                delta_hydropathy: hb.delta_hydropathy,
                delta_charge: hb.delta_charge,
            });
        }

        let tree_length: f64 = tree
            .nodes
            .iter()
            .filter(|nd| !nd.is_leaf)
            .map(|nd| nd.len_left + nd.len_right)
            .sum();
        let newick_tree = format!("{};", format_newick_node(&tree.nodes, tree.root));

        reports.push(ComponentAncestorsReport {
            component_id: comp.comp_id,
            mode: arch.mode,
            alphabet: syms.clone(),
            log_likelihood,
            tree_length,
            newick_tree,
            nodes: node_reports,
            bubble_profiles,
        });
    }

    if reports.is_empty() {
        return Err("No valid components with >= 2 taxa for ancestral reconstruction".to_string());
    }
    Ok(reports)
}

pub fn write_ancestors_fasta_str(
    reports: &[ComponentAncestorsReport],
    global_core_only: bool,
) -> String {
    let mut out = String::new();
    let multi = reports.len() > 1;
    for comp in reports {
        for nd in &comp.nodes {
            let seq = if global_core_only {
                &nd.map_sequence_global_core
            } else {
                &nd.map_sequence
            };
            if multi {
                out.push_str(&format!(
                    ">{} component={} mean_P={:.4} H_bits={:.3}\n{}\n",
                    nd.label, comp.component_id, nd.mean_map_posterior, nd.mean_entropy_bits, seq
                ));
            } else {
                out.push_str(&format!(
                    ">{} mean_P={:.4} H_bits={:.3}\n{}\n",
                    nd.label, nd.mean_map_posterior, nd.mean_entropy_bits, seq
                ));
            }
        }
    }
    out
}

pub fn write_ancestors_profiles_tsv_str(reports: &[ComponentAncestorsReport]) -> String {
    let mut out = String::new();
    let Some(first) = reports.first() else {
        return out;
    };
    out.push_str("Comp\tNode\tSite\tScale\tState\tp_max\tH_bits");
    for sym in &first.alphabet {
        out.push_str(&format!("\tp_{sym}"));
    }
    out.push('\n');

    for comp in reports {
        for nd in &comp.nodes {
            for sp in &nd.sites {
                if !sp.present || sp.is_gap {
                    continue;
                }
                let sc_str = match sp.scale {
                    ColumnScale::GlobalFine => "GlobalFine",
                    ColumnScale::CladeLocalFine => "CladeLocalFine",
                    ColumnScale::LineagePrivate => "LineagePrivate",
                };
                out.push_str(&format!(
                    "{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}",
                    comp.component_id,
                    nd.label,
                    sp.col_index + 1,
                    sc_str,
                    sp.map_state,
                    sp.map_posterior,
                    sp.entropy_bits
                ));
                for &p in &sp.probs {
                    out.push_str(&format!("\t{p:.6}"));
                }
                out.push('\n');
            }
        }
    }
    out
}
