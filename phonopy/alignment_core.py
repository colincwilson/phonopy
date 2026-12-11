# Implementations of algorithms for sequence alignment,
# heavily modified from string2string alignment/classical.py

from collections import deque, namedtuple
import numpy as np

Alignment = namedtuple(
    "Alignment",
    ["seqs", "indices", "score", "score_matrix"],
    defaults=(None, None, 0., None),
)


# # # # # # # # # #
class StringAlignment:
    """
    Parent class for all alignment algorithms.
    """

    def __init__(
        self,
        match_weight=1.,
        mismatch_weight=-1.,
        gap_weight=-1.,
        gap_sym="-",
        match_func=None,
    ):
        r"""
        Args:
            match_weight (scalar): Weight for a match (default: 1).
            mismatch_weight (scalar): Weight for a mismatch (default: -1).
            gap_weight (scalar): Weight for a gap (default: -1).
            gap_sym (str): Symbol for a gap (default: "-").
            match_func (function): Function that specifies match weights/costs
            for symbol pairs (default: None).
        """
        self.match_weight = match_weight
        self.mismatch_weight = mismatch_weight
        self.gap_weight = gap_weight
        self.gap_sym = gap_sym
        self.match_func = match_func

    def get_bool_match(
        self,
        c1,
        c2,
    ):
        """
        Returns whether two symbols match according to the match
        function if it exists, otherwise boolean equality.

        Args:
            c1: First symbol.
            c2: Second symbol.
        """
        if self.match_func:
            match_weight = self.match_func(c1, c2)
            return (match_weight >= 0)  # checkme, or == 1 ?
        return (c1 == c2)

    def get_match_weight(
        self,
        c1,
        c2,
    ):
        """
        Returns match weight of two symbols according to the match
        function if it exists, otherwise using mismatch weight.

        Args:
            c1: First symbol.
            c2: Second symbol.
        """
        if self.match_func:
            match_weight = self.match_func(c1, c2)
            return match_weight
        if c1 == c2:
            return self.match_weight
        else:
            return self.mismatch_weight

    def get_gap_weight(
        self,
        c,
    ) -> float:
        """
        Returns the weight of matching a symbol with a gap according to the match function if it exists, otherwise using gap weight.

        Args:
            c: Symbol.
        """
        if self.match_func:
            gap_weight = self.match_func(c, self.gap_sym)
            return gap_weight
        return self.gap_weight

    def get_score(
        self,
        c1,
        c2,
    ):
        """
        Returns the score of matching two symbols according to the match function if it exists, otherwise using match/mismatch/gap weights.

        Args:
            c1: First symbol.
            c2: Second symbol.
        """
        if self.match_func:
            score = self.match_func(c1, c2)
            return score
        if c1 == c2:
            return self.match_weight
        if c1 == self.gap_sym or c2 == self.gap_sym:
            return self.gap_weight
        return self.mismatch_weight

    def get_alignment_score(
        self,
        seq1,
        seq2,
    ):
        """
        Returns the alignment score of two sequences (i.e., the sum
        of the scores of the aligned characters).

        Args:
            seq1: First sequence.
            seq2: Second sequence.
        """
        score = 0.
        for c1, c2 in zip(seq1, seq2):
            score += self.get_score(c1, c2)
        return score

    def get_alignment_pairs(
        self,
        seq1,
        seq2,
    ):
        """
        Return pairs of aligned symbols along with their scores.

        Args:
            seq1: First sequence.
            seq2: Second sequence.
        """
        alignment_pairs = []
        for c1, c2 in zip(seq1, seq2):
            score = self.get_score(c1, c2)
            alignment_pairs.append((c1, c2, score))
        return alignment_pairs


# # # # # # # # # #
class NeedlemanWunsch(StringAlignment):

    def __init__(
        self,
        match_weight=1.,
        mismatch_weight=-1.,
        gap_weight=-1.,
        gap_sym="-",
        match_func=None,
    ):
        r"""
        Needleman-Wunsch algorithm, used to compute global sequence alignments.
        
        Reference: [Needleman1970]_

        Args:
            match_weight (scalar): Weight of a match (default: 1.).
            mismatch_weight (scalar): Weight of a mismatch (default: -1.).
            gap_weight (scalar): Weight of a gap (default: -1.).
            match_func (function): Function that specifies match weights/costs
            for symbol pairs (default: None).
            gap_sym (str): Gap symbol (default: "-").
            
        .. [Needleman1970] Needleman, S.B. and Wunsch, C.D., 1970. A General Method Applicable to the Search for Similarities in the Amino Acid Sequence of Two Proteins. Journal of Molecular Biology, 48(3), pp.443-453.
        """
        super().__init__(
            match_weight=match_weight,
            mismatch_weight=mismatch_weight,
            gap_weight=gap_weight,
            match_func=match_func,
            gap_sym=gap_sym,
        )

    def backtrack(
        self,
        score_matrix,
        seq1,
        seq2,
    ):
        r"""
        Auxilary function, used by get_alignment(), that backtracks in the
        score matrix to get a sequence alignment.

        Args:
            score_matrix: Score matrix.
            seq1: First sequence.
            seq2: Second sequence.

        .. note::
            * The score matrix is assumed to be a 2D numpy array.
            * There might be multiple optimal alignments. This function returns one of the optimal alignments.
            * The backtracking step has a time complexity of :math:`O(m + n)`, where :math:`n` and :math:`m` are the lengths of the sequences seq1 and seq2, respectively.
        """

        # Lengths of the sequences.
        len1 = len(seq1)
        len2 = len(seq2)

        # Initialize aligned sequences.
        aligned_seq1 = deque()
        aligned_seq2 = deque()

        # Initialize the current position.
        i = len1
        j = len2

        # Backtrack until the current position is (0, 0).
        while i > 0 and j > 0:
            # If the current position is the result of a match/mismatch, add the symbols to the aligned sequences and move to along the diagonal.
            if score_matrix[i, j] == score_matrix[i - 1, j - 1] + \
                self.get_score(seq1[i - 1], seq2[j - 1]):
                insert_seq1 = seq1[i - 1]
                insert_seq2 = seq2[j - 1]
                i -= 1
                j -= 1
            # If the current position is the result of a gap in seq1, add a gap to aligned_seq1, add the symbol to aligned_seq2, and move to the left.
            elif score_matrix[i,j] == score_matrix[i, j - 1] + \
                self.get_gap_weight(seq2[j - 1]):
                insert_seq1 = self.gap_sym
                insert_seq2 = seq2[j - 1]
                j -= 1
            # If the current position is the result of a gap in seq2, add a gap to aligned_seq2, add the symbol to aligned_seq1, and move up.
            elif score_matrix[i, j] == score_matrix[i - 1, j] + \
                self.get_gap_weight(seq1[i - 1]):
                insert_seq1 = seq1[i - 1]
                insert_seq2 = self.gap_sym
                i -= 1

            # Prepend the symbols to the aligned sequences.
            aligned_seq1.appendleft(insert_seq1)
            aligned_seq2.appendleft(insert_seq2)

        # If there are remaining symbols in seq1, prepend them to aligned_seq1 with corresponding gaps in aligned_seq2.
        while i > 0:
            insert_seq1 = seq1[i - 1]
            insert_seq2 = self.gap_sym
            aligned_seq1.appendleft(insert_seq1)
            aligned_seq2.appendleft(insert_seq2)
            i -= 1

        # If there are remaining symbols in seq2, prepend them to aligned_seq2 with corresponding gaps in aligned_seq1.
        while j > 0:
            insert_seq1 = self.gap_sym
            insert_seq2 = seq2[j - 1]
            aligned_seq1.appendleft(insert_seq1)
            aligned_seq2.appendleft(insert_seq2)
            j -= 1

        # Return the aligned sequences.
        aligned_seq1 = tuple(aligned_seq1)
        aligned_seq2 = tuple(aligned_seq2)
        ret = Alignment(seqs=(aligned_seq1, aligned_seq2))
        return ret

    def get_alignment(
        self,
        seq1,
        seq2,
        return_score_matrix=False,
    ):
        r"""
        Compute alignment of two sequences with the Needleman-Wunsch algorithm.

        Args:
            seq1: First sequence.
            seq2: Second sequence.
            return_score_matrix (bool): Whether to return the score matrix. (Default: False)

        .. note::
            * There might be multiple optimal alignments. This function returns one of the optimal alignments.
            * The time complexity of this function is :math:`O(nm)`, where :math:`n` and :math:`m` are the lengths of the sequences seq1 and seq2, respectively.
            * The space complexity of this function is :math:`O(nm)`.
        """

        # Lengths of the sequences.
        len1 = len(seq1)
        len2 = len(seq2)

        # Initialize the score matrix.
        score_matrix = np.zeros((len1 + 1, len2 + 1))

        # Initialize the first row and column of the score matrix.
        for i in range(1, len1 + 1):
            score_matrix[i, 0] = score_matrix[i - 1, 0] \
                + self.get_gap_weight(seq1[i - 1])
        for j in range(1, len2 + 1):
            score_matrix[0, j] = score_matrix[0, j - 1] \
                + self.get_gap_weight(seq2[j - 1])

        # Dynamic programming algorithm.
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                # Get the scores of the three possible paths.
                match_score = score_matrix[i - 1, j - 1] + \
                    self.get_match_weight(seq1[i - 1], seq2[j - 1])
                delete_score = score_matrix[i - 1, j] + \
                    self.get_gap_weight(seq1[i - 1])
                insert_score = score_matrix[i, j - 1] + \
                    self.get_gap_weight(seq2[j - 1])

                # Get the maximum score.
                max_score = max(match_score, delete_score, insert_score)

                # Fill the score matrix.
                score_matrix[i, j] = max_score

        # Get the alignment.
        ret = self.backtrack(score_matrix, seq1, seq2)

        # Return the alignment and the score matrix.
        if return_score_matrix:
            ret = ret._replace(score_matrix=score_matrix)
        return ret


# # # # # # # # # #
# Hirschberg algorithm (linear space algorithm).
# todo


# # # # # # # # # #
class SmithWaterman(NeedlemanWunsch):

    def __init__(
        self,
        match_weight=1.,
        mismatch_weight=-1.,
        gap_weight=-1.,
        gap_sym="-",
        match_func=None,
        alpha=0.,
        beta=0.,
        gamma=0.,
    ):
        r"""
        Smith-Waterman algorithm, used for local alignment of sequences.

        Arguments:
            match_weight (scalar): Weight of a match (default: 1).
            mismatch_weight (scalar): Weight of a mismatch (default: -1).
            gap_weight (scalar): Weight of a gap (default: -1).
            gap_sym (str): Symbol used to represent a gap (default: "-").
            match_func (function): Function that specifies match weights/costs
            for symbol pairs (default: None).
            alpha (scalar): Weight of leading gaps in first sequence (default: 0).
            beta (scalar): Weight of trailing gaps in second sequence (default: 0).
            gamma (scalar): Weight of trailing gaps in first sequence and leading gaps in second sequence; used to penalize non-contiguity in self-alignments (default: 0).
            
        .. note::
            * The default values are the same as the Needleman-Wunsch algorithm.
            * The Smith-Waterman algorithm can be thought of a variant of the Needleman-Wunsch algorithm, where the max function is replaced by the max function with 0 as the default value and the first row and column of the score matrix are initialized to 0.

            .. math::
                :nowrap:

                \begin{align}
                    \texttt{max score} &= \texttt{max}(\texttt{match score}, \texttt{delete score}, \texttt{insert score}, 0)
                \end{align}

            * We only need to override the get_alignment and backtrack functions of the NeedlemanWunsch class.
            * The space and time complexities of the Smith-Waterman algorithm are the same as the Needleman-Wunsch algorithm, that is, :math:`O(mn)` and :math:`O(mn)`, respectively, where :math:`n` and :math:`m` are the lengths of the two strings (or lists of strings).
        """

        super().__init__(
            match_weight=match_weight,
            mismatch_weight=mismatch_weight,
            gap_weight=gap_weight,
            match_func=match_func,
            gap_sym=gap_sym,
        )
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def get_alignment(
        self,
        seq1,
        seq2,
        alpha=None,
        beta=None,
        gamma=None,
        return_score_matrix=False,
    ):
        r"""
        Compute the optimal local alignment of two sequences using the Smith-Waterman algorithm.

        Args:
            seq1: First sequence.
            seq2: Second sequence.
            alpha (scalar): Weight of leading gaps in first sequence (default: 0).
            beta (scalar): Weight of trailing gaps in second sequence (default: 0).
            gamma (scalar): Weight of trailing gaps in first sequence and leading gaps in second sequence; used to penalize non-contiguity in self-alignments (default: 0).
            return_score_matrix (bool): Whether to return the score matrix (default: False)

        .. note::
            * The Smith-Waterman algorithm is a dynamic programming algorithm that finds the optimal local alignment between two strings (or list of strings).
            * When gamma is less than zero, two penalty terms are applied:
              - Terminal penalty: gamma * (len1 - i) for ending at position i in seq1 (encourages ending at the last symbol)
              - Initial penalty: gamma * j for starting at position j in seq2 (encourages starting at the beginning at the first symbol)
            * The backtrack pointer array tracks the optimal path independently of score matrix values, which may be negative when gamma != 0.
        """
        # Use default gamma if not specified.
        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta
        gamma = self.gamma if gamma is None else gamma

        # Lengths of the sequences.
        len1 = len(seq1)
        len2 = len(seq2)

        # Initialize the score matrix and backtrack pointer matrix.
        # backtract_ptr encodes: 0=start/reset, 1=diag, 2=up (gap in seq2), 3=left (gap in seq1)
        score_matrix = np.zeros((len1 + 1, len2 + 1))
        backtrack_ptr = np.zeros((len1 + 1, len2 + 1), dtype=int)

        # Initialize the first row with penalty based on starting position in seq2 (i.e., penalize alignments that do not begin at the start of seq2).
        if gamma != 0:
            for j in range(1, len2 + 1):
                score_matrix[0, j] = gamma * j

        # Initialize the first column with penalty based on starting position in seq1 (i.e., penalize alignments that do not begin at the start of seq1).
        if alpha != 0:
            for i in range(1, len1 + 1):
                score_matrix[i, 0] = alpha * i

        # Track best alignment endpoint with terminal penalty.
        best_score = float("-inf")
        best_end = (0, 0)

        # Dynamic programming.
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                # Get the scores of the three possible paths.
                match_score = score_matrix[i - 1, j - 1] + \
                    self.get_match_weight(seq1[i - 1], seq2[j - 1])
                delete_score = score_matrix[i - 1, j] + \
                    self.get_gap_weight(seq1[i - 1])
                insert_score = score_matrix[i, j - 1] + \
                    self.get_gap_weight(seq2[j - 1])

                # Option to reset alignment (start fresh)
                # Starting after i symbols of seq1 and j symbols of seq2 is penalized linearly by alpha and gamma, respectively.
                reset_score = alpha * i + gamma * j

                # Determine the maximum score and corresponding direction.
                max_score = reset_score
                direction = 0  # 0 = START/RESET

                if match_score > max_score:
                    max_score, direction = match_score, 1
                if delete_score > max_score:
                    max_score, direction = delete_score, 2
                if insert_score > max_score:
                    max_score, direction = insert_score, 3

                # Fill the score matrix and pointer matrix.
                score_matrix[i, j] = max_score
                backtrack_ptr[i, j] = direction

                # Evaluate terminal score (penalty for not reaching end of seq1).
                # Also penalize linearly (beta) for not reaching end of seq2.
                terminal_score = max_score + gamma * (len1 - i) + \
                    beta * (len2 - j)

                if terminal_score > best_score:
                    best_score = terminal_score
                    best_end = (i, j)

        #print(best_score, best_end)

        # Get the alignment using the backtrack pointer matrix.
        align = self.backtrack(
            backtrack_ptr,
            seq1,
            seq2,
            best_end=best_end,
        )

        # Offsets/gaps in alignment.
        start_gap, end_gap, contig_gap = self.get_gaps(align)
        align = align._replace(
            start_gap=start_gap,
            end_gap=end_gap,
            contig_gap=contig_gap,
        )

        # Score matrix.
        if return_score_matrix:
            align = align._replace(score_matrix=score_matrix)

        return align

    def backtrack(
        self,
        backtrack_ptr,
        seq1,
        seq2,
        best_end=None,
    ):
        """
        Backtrack through alignment using pointer matrix.

        Args:
            backtrack_ptr: Backtrack pointer matrix (0=start/reset, 1=diag, 2=up, 3=left).
            seq1: First sequence.
            seq2: Second sequence.
            best_end: Tuple (i, j) indicating the ending position of the best alignment.

        .. note::
            * This version uses the backtrack pointer matrix instead of the score matrix values.
            * The pointer at each position (i, j) encodes which direction the optimal path came from:
              - 0: start/reset (alignment begins/resets at this position)
              - 1: diag (diagonal move, characters matched or substituted)
              - 2: up (vertical move, delete from seq1)
              - 3: left (horizontal move, insert to seq1/gap in seq2)
            * Backtracking terminates when it encounters a pointer value of 0 (start/reset).
        """
        # Initialize the aligned substrings.
        aligned_seq1 = deque()
        aligned_seq2 = deque()

        # Use provided best_end.
        i, j = best_end
        end_i, end_j = i, j

        # Backtrack using pointer matrix until we hit a START (0).
        while backtrack_ptr[i, j] != 0:
            direction = backtrack_ptr[i, j]

            if direction == 1:  # diag: match or substitution
                insert_seq1 = seq1[i - 1]
                insert_seq2 = seq2[j - 1]
                i -= 1
                j -= 1
            elif direction == 2:  # up: delete from seq1 (gap in seq2)
                insert_seq1 = seq1[i - 1]
                insert_seq2 = self.gap_sym
                i -= 1
            elif direction == 3:  # left: insert to seq1 (gap in seq1)
                insert_seq1 = self.gap_sym
                insert_seq2 = seq2[j - 1]
                j -= 1
            else:
                # Should not reach here if pointers are set correctly.
                break

            # Add the characters to the aligned strings.
            aligned_seq1.appendleft(insert_seq1)
            aligned_seq2.appendleft(insert_seq2)

        # Convert aligned sequences to tuples for hashing.
        aligned_seq1 = tuple(aligned_seq1)
        aligned_seq2 = tuple(aligned_seq2)

        align = Alignment(seqs=(aligned_seq1, aligned_seq2),
                          indices=((i, end_i), (j, end_j)))

        # Return the aligned sequences, optionally with range indices.
        return align
