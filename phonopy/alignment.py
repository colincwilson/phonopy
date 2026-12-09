# Alignment (including self-alignment) and identification of contextual edits
# of strings or other sequences, possibly weighted by feature similarity.
# todo: add other (self-)alignment methods, see wyfst/extra
import re, sys
import heapq
import numpy as np
import matplotlib.pyplot as plt
from collections import namedtuple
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
    Aligner for pairs of sequences (strings / lists / tuples) using the
    Needleman-Wunsch algorithm.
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
        Get edit operations (insertions, deletions, substitutions) from an
        alignment.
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
    Self-aligner for a single sequence (string / list / tuple) using the
    Smith-Waterman algorithm.
    """

    def __init__(self,
                 match_func=None,
                 theta=0.75,
                 gamma=0.,
                 epsilon=phon_config.epsilon,
                 verbose=False):
        if match_func is None:
            self.match_func_theta = self.get_match_func(theta)
            self.match_func = self.get_match_func(0.0)
        else:
            self.match_func_theta = match_func
            self.match_func = match_func
        self.exact_match_func = \
            lambda seg1, seg2: 1.0 if seg1 == seg2 else 0.0
        self.theta = theta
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

    def get_alignment(self,
                      x,
                      gamma=None,
                      sep=" ",
                      incremental=True,
                      verbose=None):
        """
        Find the best alignment of non-overlapping substrings of a 
        string/tuple/list using the Smith-Waterman algorithm.
        If incremental is True, process each prefix of the string and 
        return the best alignment for each prefix.
        """
        if gamma is None:
            gamma = self.gamma

        if isinstance(x, (list, tuple)):
            x_ = x
        elif sep is not None and sep != "":
            x_ = x.split(sep)
        else:
            x_ = list(x)
        xlen = len(x_)

        verbose_flag = verbose if (verbose is not None) else self.verbose

        # Initialize an empty list to store the results
        ret = []

        # Iterate over prefixes if incremental, else entire string.
        if incremental:
            prefix_posns = range(2, xlen + 1)
        else:
            prefix_posns = [xlen]

        # Iterative over prefixes.
        idx = 0
        for l in prefix_posns:
            prefix = x_[:l]
            # Find best alignment within prefix.
            salign_best = None
            score_best = None
            # Iterate over split/offset points within prefix.
            for k in range(1, len(prefix)):
                prefix_ = prefix[:k]
                _suffix = prefix[k:]

                # Use thresholded match function if segment similarities are
                # bounded below by zero, to penalize spuriously long alignments.
                self.aligner.match_func = self.match_func_theta
                align = self.aligner.get_alignment(
                    prefix_,
                    _suffix,
                    gamma=gamma,
                    return_indices=True,
                )

                # Unthresholded alignment score.
                # note: not normalized by min_span_len
                self.aligner.match_func = self.match_func
                score = self.aligner.get_alignment_score(
                    align.seqs[0],
                    align.seqs[1],
                )
                score = float(score)

                # Aligned symbol pairs with scores.
                alignment_pairs = self.aligner.get_alignment_pairs(
                    align.seqs[0],
                    align.seqs[1],
                )
                # score = float(score) / min_span_len \
                #     if min_span_len > 0 else 0.0

                # Exact match alignment score.
                # note: not normalized by min_span_len
                self.aligner.match_func = self.exact_match_func
                exact_score = self.aligner.get_alignment_score(
                    align.seqs[0],
                    align.seqs[1],
                )
                exact_score = float(exact_score)
                # exact_score = float(exact_score) / min_span_len \
                #     if min_span_len > 0 else 0.0

                # Penalty for non-contiguity.
                gamma_score = align.gamma_score

                # Object for this alignment.
                salign = SelfAlignment(
                    score=score,
                    exact_score=exact_score,
                    gamma_score=gamma_score,
                    x=x,
                    k=k,
                    l=l,
                    align=align,
                    alignment_pairs=alignment_pairs,
                )

                # Sort alignments by score, exact match score, order (idx).
                ret.append((score, exact_score, idx, salign))
                if score_best is None or score > score_best:
                    score_best = score
                    salign_best = salign
                idx += 1

            if verbose_flag:
                print(f"prefix len {p}, {salign_best.pprint()}, {score_best}")

        ret = list(ret)
        heapq.heapify_max(ret)
        ret = [heapq.heappop_max(ret)[-1] for _ in range(len(ret))]
        return ret


class SelfAlignment():
    """
    Self-alignment result.
    todo: get aligned character pairs
    """

    def __init__(self, score, exact_score, gamma_score, x, k, l, align,
                 alignment_pairs):
        self.score = score  # Alignment score.
        self.exact_score = exact_score  # Exact match score.
        self.gamma_score = gamma_score  # Penalty for non-contiguity.
        self.x = x  # Source string/sequence.
        self.k = k  # Split/offset position within prefix.
        self.l = l  # Prefix length.
        self.align = align  # Alignment object (see string2string.alignment).
        self.alignment_pairs = alignment_pairs  # Aligned character pairs with scores.
        # Lengths of aligned spans, and maximum span length.
        self.span1_len, self.span2_len = self.get_span_lengths(align)
        self.min_span_len = min(self.span1_len, self.span2_len)

    def __rep__(self):
        return f"SelfAlignment(score={self.score}, exact_score={self.exact_score}, gamma_score={self.gamma_score}, x={self.x}, k={self.k}, l={self.l}, span1_len={self.span1_len}, span2_len={self.span2_len}, align={self.align})"

    def __str__(self):
        ret = f"{self.pprint()} (score={self.score:0.3f}, exact_score={self.exact_score}, gamma_score={self.gamma_score:0.3f}, min_span_len={self.min_span_len})"
        return ret

    def pprint(self, sep=" "):
        # todo: add correspondence indices to aligned spans,
        # ignoring epsilons.
        x = self.x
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

        if isinstance(x, (list, tuple)):
            x_ = x
        elif sep is not None and sep != "":
            x_ = x.split(sep)
        else:
            x_ = list(x)

        # Place brackets around each aligned span.
        y = x_[:span1[0]]
        if span1[0] < span1[1]:
            y += ["⟨"] + x_[span1[0]:span1[1]] + ["⟩"]
        y += x_[span1[1]:span2[0]]
        if span2[0] < span2[1]:
            y += ["⟨"] + x_[span2[0]:span2[1]] + ["⟩"]
        y += x_[span2[1]:]
        y = " ".join(y)

        return y

    @classmethod
    def adjust_indices(cls, align, offset):
        """
        Adjust the indices of an alignment to account for the fact that the
        beginning of the second string is offset relative to the first string.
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
    x = "abcd-cdab"  # Overlapping substrings.
    x = x.replace("-", "")
    x = strings.str_sep(x)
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
