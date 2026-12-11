# Alignment (including self-alignment) and identification of contextual
# edits of strings or other sequences, possibly weighted by feature similarity.
# todo: add other (self-)alignment methods, see wyfst/extra
import sys
import heapq
import numpy as np
import matplotlib.pyplot as plt
from pprint import pprint

#import panphon
#sys.path.append("/home/colin/Library/Python/string2string")
#from string2string.alignment import NeedlemanWunsch, SmithWaterman
from phonopy import config as phon_config
from phonopy import (features, strings)
from phonopy.alignment_core import NeedlemanWunsch, SmithWaterman

fm = features.read_features()

# # # # # # # # # #


class Aligner():
    """
    Aligner for pairs of sequences (strings / lists / tuples) using the Needleman-Wunsch algorithm.
    """

    def __init__(self, match_func=None, epsilon=phon_config.epsilon):
        if match_func is None:
            match_func = self.match_func_default
        self.match_func = match_func
        self.epsilon = epsilon
        self.aligner = NeedlemanWunsch(match_func=match_func, gap_sym=epsilon)

    def match_func_default(self, seg1, seg2):
        """
        Default match function returning segment similarity.
        """
        return features.segment_similarity(fm, seg1, seg2)

    def get_alignment(self, seq1, seq2, sep=" ", return_score_matrix=True):
        """
        Return minimum-cost alignment and contextual edits for a
        pair of sequences (strings / lists / tuples).
        """
        if isinstance(seq1, str):
            seq1 = strings.str_list(seq1, sep=sep)
        if isinstance(seq2, str):
            seq2 = strings.str_list(seq2, sep=sep)

        align = self.aligner.get_alignment(
            seq1, seq2, return_score_matrix=return_score_matrix)

        edits = self.get_edits(align)
        return align, edits

    def get_edits(self, align):
        """
        Get edit operations (insertions, deletions, substitutions) from an alignment.
        """
        epsilon = self.epsilon
        seq1, seq2 = align.seqs
        edits = list(zip(seq1, seq2))

        # Collapse consecutive insertions or deletions.
        collapsed_edits = []
        for edit in edits:
            if len(collapsed_edits) == 0:
                collapsed_edits.append(edit)
                continue
            prev_edit = collapsed_edits[-1]
            if (prev_edit[0] == epsilon and edit[0] == epsilon):
                collapsed_edits[-1] = \
                    (epsilon, prev_edit[1] + " " + edit[1])
            elif (prev_edit[1] == epsilon and edit[1] == epsilon):
                collapsed_edits[-1] = \
                    (prev_edit[0] + " " + edit[0], epsilon)
            else:
                collapsed_edits.append(edit)

        # Represent change edits in context.
        context_edits = []
        for i, edit in enumerate(collapsed_edits):
            if edit[0] == edit[1]:
                continue
            context_edit = f"{edit[0]} -> {edit[1]} / {collapsed_edits[i-1][0]} __ {collapsed_edits[i+1][0]}"
            context_edits.append(context_edit)

        return context_edits


class SelfAligner():
    """
    Self-aligner for a single sequence (string / list / tuple) using the Smith-Waterman algorithm.
    """

    def __init__(self,
                 match_func=None,
                 theta=0.75,
                 alpha=0.,
                 beta=0.,
                 gamma=0.,
                 epsilon=phon_config.epsilon,
                 verbose=False):
        if match_func is None:
            self.match_func_theta = self.get_match_func(theta)
            self.match_func = self.get_match_func(0.0)
        else:
            self.match_func_theta = match_func
            self.match_func = match_func
        self.match_func_exact = \
            lambda seg1, seg2: 1.0 if seg1 == seg2 else 0.0
        self.theta = theta
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.epsilon = epsilon
        self.aligner = SmithWaterman(match_func=match_func, gap_sym=epsilon)
        self.verbose = verbose

    def get_match_func(self, theta):
        """
        Default match function returning segment similarity.
        """

        def match_func(seg1, seg2):
            return features.segment_similarity(
                fm,
                seg1,
                seg2,
                sim_func=features.overlap_similarity,
                feature_weights=None,
                theta=theta,
                indel_weight=-1.0)

        return match_func

    def get_gaps(self, k, l, align):
        """
        Get offsets/gaps in a self-alignment.
        """
        len1 = k
        len2 = l - k
        (start_i, end_i), (start_j, end_j) = align.indices
        gap_start = start_i  # Gap from start of seq1.
        gap_end = len2 - end_j  # Gap from end of seq2.
        gap_contig = (len1 - end_i) + start_j  # Contiguity gap.
        return (gap_start, gap_end, gap_contig)

    def get_alignment(self,
                      seq,
                      alpha=None,
                      beta=None,
                      gamma=None,
                      sep=" ",
                      incremental=False,
                      verbose=None):
        """
        Find the best alignment of non-overlapping substrings of a string/tuple/list using the Smith-Waterman algorithm. If incremental is True, process each prefix of the string and return the best alignment for each prefix.
        """
        # Gap penalties.
        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta
        gamma = self.gamma if gamma is None else gamma
        verbose = self.verbose if verbose is None else verbose

        # Sequence for self-alignment.
        if isinstance(seq, (list, tuple)):
            seq_ = seq
        elif sep is not None and sep != "":
            seq_ = seq.split(sep)
        else:
            seq_ = list(seq)
        n = len(seq_)

        # Initialize an empty list to store the results
        ret = []

        # Iterate over prefixes if incremental, else entire string.
        if incremental:
            prefix_posns = range(2, n + 1)
        else:
            prefix_posns = [n]

        # Iterative over prefixes.
        idx = 0
        for l in prefix_posns:
            prefix = seq_[:l]
            # Find best alignment within prefix.
            salign_best = None
            score_best = None
            # Iterate over split/offset points within prefix.
            for k in range(1, len(prefix)):
                seq1 = prefix[:k]
                seq2 = prefix[k:]
                # print(seq1, seq2)

                # Use thresholded match function if segment similarities are
                # bounded below by zero, to penalize spuriously long alignments.
                self.aligner.match_func = self.match_func_theta
                align = self.aligner.get_alignment(
                    seq1,
                    seq2,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                )

                # Unthresholded alignment score.
                # note: not normalized by min_span_len
                self.aligner.match_func = self.match_func
                score = self.aligner.get_alignment_score(
                    align.seqs[0],
                    align.seqs[1],
                )
                score = float(score)

                # Exact match alignment score.
                # note: not normalized by min_span_len
                self.aligner.match_func = self.match_func_exact
                score_exact = self.aligner.get_alignment_score(
                    align.seqs[0],
                    align.seqs[1],
                )
                score_exact = float(score_exact)

                # Offsets/gaps in a self-alignment
                gap_start, gap_end, gap_contig = self.get_gaps(k, l, align)

                # Aligned symbol pairs with scores.
                alignment_pairs = self.aligner.get_alignment_pairs(
                    align.seqs[0],
                    align.seqs[1],
                )

                # Object for this alignment.
                salign = SelfAlignment(
                    seq=seq,
                    k=k,
                    l=l,
                    align=align,
                    alignment_pairs=alignment_pairs,
                    score=score,
                    score_exact=score_exact,
                    gap_start=gap_start,
                    gap_end=gap_end,
                    gap_contig=gap_contig,
                )

                # Sort alignments by score, exact match score, order (idx).
                ret.append((score, score_exact, idx, salign))
                if score_best is None or score > score_best:
                    score_best = score
                    salign_best = salign
                idx += 1

            if verbose:
                print(f"prefix len {l}, {salign_best.pprint()}, {score_best}")

        ret = list(ret)
        heapq.heapify_max(ret)
        ret = [heapq.heappop_max(ret)[-1] for _ in range(len(ret))]
        return ret


class SelfAlignment():
    """
    Self-alignment result.
    todo: get aligned character pairs
    """

    def __init__(self, seq, k, l, align, alignment_pairs, score, score_exact,
                 gap_start, gap_end, gap_contig):
        self.seq = seq  # Sequence for self-alignment.
        self.k = k  # Split/offset position within prefix.
        self.l = l  # Prefix length.
        self.align = align  # Alignment object (see string2string.alignment).
        self.alignment_pairs = alignment_pairs  # Aligned character pairs with scores.
        self.score = score  # Alignment score.
        self.score_exact = score_exact  # Exact match score.
        self.gap_start = gap_start  # Gap from start of seq1.
        self.gap_end = gap_end  # Gap from end of seq2.
        self.gap_contig = gap_contig  # Contiguity gap.
        # Lengths of aligned spans.
        self.span1_len, self.span2_len = self.get_span_lengths(align)
        # Minimum span length.
        self.min_span_len = min(self.span1_len, self.span2_len)

    def __rep__(self):
        return f"SelfAlignment(seq={self.seq}, k={self.k}, l={self.l}, align={self.align}, alignment_pairs={self.alignment_pairs}, gap_start={self.gap_start}, gap_end={self.gap_end}, gap_contig={self.gap_contig}, span1_len={self.span1_len}, span2_len={self.span2_len}, min_span_len={self.min_span_len})"

    def __str__(self):
        ret = f"{self.pprint()} (k={self.k}, l={self.l}, score={self.score:0.3f}, score_exact={self.score_exact}, gap_start={self.gap_start}, gap_end={self.gap_end}, gap_contig={self.gap_contig}, min_span_len={self.min_span_len})"
        return ret

    def pprint(self, sep=" "):
        # todo: add correspondence indices to aligned spans,
        # ignoring epsilons.
        seq = self.seq
        k = self.k
        l = self.l
        align = self.align
        align_seqs = align.seqs
        align_indices = align.indices
        if align_seqs is None or len(align_seqs[0]) == 0 or len(
                align_seqs[1]) == 0:
            return None
        if align_indices is None:
            return None

        span1, span2 = self.adjust_indices(align, k)

        if isinstance(seq, (list, tuple)):
            seq_ = seq
        elif sep is not None and sep != "":
            seq_ = seq.split(sep)
        else:
            seq_ = list(seq)

        # Mark up aligned spans, split point, and prefix length.
        if span1[0] < span1[1]:
            seq_[span1[0]] = "⟨=" + seq_[span1[0]]
            seq_[span1[1] - 1] = seq_[span1[1] - 1] + "=⟩"
        if span2[0] < span2[1]:
            seq_[span2[0]] = "⟨=" + seq_[span2[0]]
            seq_[span2[1] - 1] = seq_[span2[1] - 1] + "=⟩"
        seq_[span1[0]] = "[=" + seq_[span1[0]]
        seq_[k] = "|=" + seq_[k]
        seq_[l - 1] = seq_[l - 1] + "=]"
        ret = " ".join(seq_)
        ret = ret.replace("=", " ")
        return ret

    @classmethod
    def adjust_indices(cls, align, offset):
        """
        Adjust the indices of an alignment to account for the fact that the beginning of the second string is offset relative to the first string.
        """
        if align.indices is None:
            return None
        span1 = align.indices[0]
        span2 = align.indices[1]
        span2 = (span2[0] + offset, span2[1] + offset)
        return (span1, span2)

    @classmethod
    def get_span_lengths(cls, align):
        """
        Get lengths of aligned spans.
        """
        span1, span2 = align.indices
        span1_len = (span1[1] - span1[0])
        span2_len = (span2[1] - span2[0])
        return (span1_len, span2_len)


# # # # # # # # # #

if __name__ == "__main__":
    bos = phon_config.bos
    eos = phon_config.eos

    aligner = Aligner(epsilon=phon_config.epsilon)
    x_str = strings.str_split(f"{bos}satu{eos}")
    y_str = strings.str_split(f"{bos}satuɲa{eos}")
    alignment, edits = aligner.get_alignment(x_str, y_str, sep=" ")
    print(f"Edits for alignment of {x_str} and {y_str}")
    print(edits)
    print()
    #sys.exit(0)

    # Self-alignment examples.
    self_aligner = SelfAligner(epsilon=phon_config.epsilon)

    x = "mloya-mlayu"  # Javanes echo reduplication.

    xs = ["abcdcdab", "ababcd"]
    for x in xs:
        x = x.replace("-", "")
        x = strings.str_sep(x)
        print(x)
        salign = self_aligner.get_alignment(x, gamma=0.0)[0]
        print(salign)

    sys.exit(0)

    examples = [
        "satu-satuɲa", "kəkaseh-kəkaseh", "sə-səpet", "asal-usol",
        "llama-llama", "doggy-oggy", "piggy-wiggy", "snalnal", "snalfak",
        "wofewo"
    ]
    x = examples[2]
    x = [x[i] for i in range(len(x)) if x[i] != "-"]
    x = "".join(x)
    print(x)
    salign = self_aligner.get_alignment(x, sep="", incremental=False)[0]
    print(salign)
    sys.exit(0)

    #x = "s a t u s a t u ɲ a"
    x = "s ə s ə p e t"
    x = x_str.split(" ")
    x_prefix = x[:4]
    x_suffix = x[4:]
    print(x_prefix, x_suffix)

    def match_func(seg1, seg2):
        return features.segment_similarity(
            fm,
            seg1,
            seg2,
            sim_func=features.overlap_similarity,
            feature_weights=None,
            theta=0.75,
            indel_weight=-1.0)

    aligner = SmithWaterman(match_func=match_func, gap_sym=phon_config.epsilon)
    align = aligner.get_alignment(x_prefix,
                                  x_suffix,
                                  return_indices=True,
                                  return_score_matrix=True)
    print(len(align))
    pprint(align)

    print(align.score_matrix)
    plt.imshow(align.score_matrix)
    plt.show()
