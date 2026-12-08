# Implementations of algorithms for sequence alignment,
# heavily modified from string2string alignment/classical.py

#import multiprocessing
from collections import deque, namedtuple
from joblib import Parallel, delayed
from tqdm import tqdm
from typing import List, Union, Tuple, Optional
import numpy as np
from string2string.misc.basic_functions import cartesian_product

Alignment = namedtuple('Alignment',
                       ['seqs', 'indices', 'score', 'score_matrix'],
                       defaults=(None, None, None, None))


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
        gap_char="-",
        match_func=None,
    ):
        r"""
        Arguments:
            match_weight (int): The weight for a match (default: 1).
            mismatch_weight (int): The weight for a mismatch (default: -1).
            gap_weight (int): The weight for a gap (default: -1).
            gap_char (str): The character for a gap (default: "-").
            match_func (function): Function that specifies match weights/costs
            for symbol pairs (default: None).
        """
        self.match_weight = match_weight
        self.mismatch_weight = mismatch_weight
        self.gap_weight = gap_weight
        self.gap_char = gap_char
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
            gap_weight = self.match_func(c, self.gap_char)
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
        if c1 == self.gap_char or c2 == self.gap_char:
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
        gap_char="-",
        match_func=None,
    ):
        r"""
        Needleman-Wunsch algorithm, used to compute global sequence alignments.
        
        Reference: [Needleman1970]_

        Args:
            match_weight (float): The weight of a match (default: 1.).
            mismatch_weight (float): The weight of a mismatch (default: -1.).
            gap_weight (float): The weight of a gap (default: -1.).
            match_func (function): Function that specifies match weights/costs
            for symbol pairs (default: None).
            gap_char (str): The gap character (default: "-").
            
        .. [Needleman1970] Needleman, S.B. and Wunsch, C.D., 1970. A General Method Applicable to the Search for Similarities in the Amino Acid Sequence of Two Proteins. Journal of Molecular Biology, 48(3), pp.443-453.
        """
        super().__init__(
            match_weight=match_weight,
            mismatch_weight=mismatch_weight,
            gap_weight=gap_weight,
            match_func=match_func,
            gap_char=gap_char,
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

        Arguments:
            score_matrix (np.ndarray): The score matrix.
            seq1: First sequence.
            seq2: Second sequence.

        .. note::
            * The score matrix is assumed to be a 2D numpy array.
            * There might be multiple optimal alignments. This function returns one of the optimal alignments.
            * The backtracking step has a time complexity of :math:`O(m + n)`, where :math:`n` and :math:`m` are the lengths of the strings str1 and str2, respectively.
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
                insert_seq1 = self.gap_char
                insert_seq2 = seq2[j - 1]
                j -= 1
            # If the current position is the result of a gap in seq2, add a gap to aligned_seq2, add the symbol to aligned_seq1, and move up.
            elif score_matrix[i, j] == score_matrix[i - 1, j] + \
                self.get_gap_weight(seq1[i - 1]):
                insert_seq1 = seq1[i - 1]
                insert_seq2 = self.gap_char
                i -= 1

            # Prepend the symbols to the aligned sequences.
            aligned_seq1.appendleft(insert_seq1)
            aligned_seq2.appendleft(insert_seq2)

        # If there are remaining symbols in seq1, prepend them to aligned_seq1 with corresponding gaps in aligned_seq2.
        while i > 0:
            insert_seq1 = seq1[i - 1]
            insert_seq2 = self.gap_char
            aligned_seq1.appendleft(insert_seq1)
            aligned_seq2.appendleft(insert_seq2)
            i -= 1

        # If there are remaining symbols in seq2, prepend them to aligned_seq2 with corresponding gaps in aligned_seq1.
        while j > 0:
            insert_seq1 = self.gap_char
            insert_seq2 = seq2[j - 1]
            aligned_seq1.appendleft(insert_seq1)
            aligned_seq2.appendleft(insert_seq2)
            j -= 1

        # Return the aligned sequences.
        ret = Alignment(strings=(list(aligned_seq1), list(aligned_seq2)))
        return ret

    def get_alignment(
        self,
        seq1,
        seq2,
        return_score_matrix=False,
    ):
        r"""
        Compute the alignment of two strings with the Needleman-Wunsch algorithm.

        Args:
            seq1: First sequence.
            seq2: Second sequence.
            return_score_matrix (bool): Whether to return the score matrix. (Default: False)

        .. note::
            * There might be multiple optimal alignments. This function returns one of the optimal alignments.
            * The time complexity of this function is :math:`O(nm)`, where :math:`n` and :math:`m` are the lengths of the strings str1 and str2, respectively.
            * The space complexity of this function is :math:`O(nm)`.
        """

        # Lengths of the sequences.
        len1 = len(seq1)
        len2 = len(seq2)

        # Initialize the score matrix.
        score_matrix = np.zeros((len1 + 1, len2 + 1))

        # Initialize the first row and column of the score matrix.
        for i in range(1, len1 + 1):
            score_matrix[i, 0] = score_matrix[i - 1, 0] + self.get_gap_weight(
                str1[i - 1])
        for j in range(1, len2 + 1):
            score_matrix[0, j] = score_matrix[0, j - 1] + self.get_gap_weight(
                str2[j - 1])

        # Dynamic programming algorithm.
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                # Get the scores of the three possible paths.
                match_score = score_matrix[i - 1, j - 1] + \
                    self.get_match_weight(str1[i - 1], str2[j - 1])
                delete_score = score_matrix[i - 1, j] + \
                    self.get_gap_weight(str1[i - 1])
                insert_score = score_matrix[i, j - 1] + \
                    self.get_gap_weight(str2[j - 1])

                # Get the maximum score.
                max_score = max(match_score, delete_score, insert_score)

                # Fill the score matrix.
                score_matrix[i, j] = max_score

        # Get the alignment.
        ret = self.backtrack(score_matrix, str1, str2)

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
        match_weight: Union[int, float] = 1,
        mismatch_weight: Union[int, float] = -1,
        gap_weight: Union[int, float] = -1,
        gap_char: str = '-',
        match_func=None,
    ) -> None:
        r"""
        Smith-Waterman algorithm, used for local alignment of sequences (e.g., DNA sequences).

        Arguments:
            match_weight (int or float): The weight of a match (default: 1).
            mismatch_weight (int or float): The weight of a mismatch (default: -1).
            gap_weight (int or float): The weight of a gap (default: -1).
            gap_char (str): The character used to represent a gap (default: '-').
            match_func (function): Function that specifies match weights/costs
            for symbol pairs (default: None).
            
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

        # Initialize the SmithWaterman class using its parent class, NeedlemanWunsch.
        super().__init__(
            match_weight=match_weight,
            mismatch_weight=mismatch_weight,
            gap_weight=gap_weight,
            match_func=match_func,
            gap_char=gap_char,
        )

    # Backtrack the score matrix.
    # Override the backtrack function of the NeedlemanWunsch class.
    def backtrack(
        self,
        score_matrix: np.ndarray,
        str1: Union[str, List[str]],
        str2: Union[str, List[str]],
        return_indices: bool = False,
    ):
        """
        This function overrides the backtrack function of the NeedlemanWunsch class to get an optimal local alignment between two strings (or list of strings).

        Arguments:
            score_matrix (numpy.ndarray): The score matrix.
            str1 (str or list of str): The first string (or list of strings).
            str2 (str or list of str): The second string (or list of strings).

        Returns:
            The aligned substrings as two tuples of characters.
            If ``return_indices`` is True, also returns the start/end slice bounds of the aligned substrings as ``((start1, end1), (start2, end2))``.

        .. note::
            * The backtrack function used in this function is different from the backtrack function used in the Needleman-Wunsch algorithm. Here we start from the position with the highest score in the score matrix and trace back to the first position that has a score of zero. This is because the highest-scoring subsequence may not necessarily span the entire length of the sequences being aligned.
            * On the other hand, the backtrack function used in the Needleman-Wunsch algorithm traces back through the entire score matrix, starting from the bottom-right corner, to determine the optimal alignment path. This is because the algorithm seeks to find the global alignment of two sequences, which means aligning them from the beginning to the end.
        """

        # Initialize the aligned substrings.
        aligned_str1 = []
        aligned_str2 = []

        # Get the position with the maximum score in the score matrix.
        # TODO(msuzgun): See if there is a faster way to get the position with the maximum score in the score matrix.
        i, j = np.unravel_index(np.argmax(score_matrix, axis=None),
                                score_matrix.shape)
        i, j = int(i), int(j)
        end_i, end_j = i, j

        # Backtrack the score matrix.
        while score_matrix[i, j] != 0:
            # Get the scores of the three possible paths.
            match_score = score_matrix[i - 1, j - 1] + self.get_match_weight(
                str1[i - 1], str2[j - 1])
            delete_score = score_matrix[i - 1, j] + self.get_gap_weight(
                str1[i - 1])
            insert_score = score_matrix[i, j - 1] + self.get_gap_weight(
                str2[j - 1])

            # Get the maximum score.
            max_score = max(match_score, delete_score, insert_score)

            # Backtrack the score matrix.
            if max_score == match_score:
                insert_str1, insert_str2 = self.add_space_to_shorter(
                    str1[i - 1], str2[j - 1])
                i -= 1
                j -= 1
            elif max_score == delete_score:
                insert_str1, insert_str2 = self.add_space_to_shorter(
                    str1[i - 1], self.gap_char)
                i -= 1
            elif max_score == insert_score:
                insert_str1, insert_str2 = self.add_space_to_shorter(
                    self.gap_char, str2[j - 1])
                j -= 1

            # Add the characters to the aligned strings.
            aligned_str1 = [insert_str1] + aligned_str1
            aligned_str2 = [insert_str2] + aligned_str2

        # # Remove the last ' | '.
        # aligned_str1 = aligned_str1[:-3]
        # aligned_str2 = aligned_str2[:-3]

        # Convert aligned sequences to tuples for hashing.
        aligned_str1 = tuple(aligned_str1)
        aligned_str2 = tuple(aligned_str2)

        if return_indices:
            ret = Alignment(strings=(aligned_str1, aligned_str2),
                            indices=((i, end_i), (j, end_j)))
        else:
            ret = Alignment(strings=(aligned_str1, aligned_str2))

        # Return the aligned substrings, optionally with range indices.
        return ret

    # Get the alignment of two strings (or list of strings).
    # Override the get_alignment function of the NeedlemanWunsch class.
    def get_alignment(
        self,
        str1: Union[str, List[str]],
        str2: Union[str, List[str]],
        return_indices: bool = False,
        return_score_matrix: bool = False,
    ):
        """
        This function overrides the get_alignment function of the NeedlemanWunsch class to get the alignment of two strings (or list of strings) by using the Smith-Waterman algorithm.

        Arguments:
            str1 (str or list of str): The first string (or list of strings).
            str2 (str or list of str): The second string (or list of strings).
            return_indices (bool): Whether to return the start/end indices of the aligned substrings instead of the aligned strings (default: False)
            return_score_matrix (bool): Whether to return the score matrix (default: False)

        Returns:
            The aligned strings as two tuples of characters.
            If return_indices is True, also returns the start/end slice
            bounds of the aligned substrings.
            If return_score_matrix is True, the score matrix is also returned.
            If both return_indices and return_score_matrix are True, the score matrix is returned as the final item.

        .. note::
            * The Smith-Waterman algorithm is a dynamic programming algorithm that finds the optimal local alignment between two strings (or list of strings).
            * This function is similar to the get_alignment function in the NeedlemanWunsch class, with two differences. First, the first row and column of the score matrix are initialized to 0. Second, the max function used in the dynamic programming solution is replaced with a max function that defaults to 0, i.e., max_score = max(match_score, delete_score, insert_score, 0).
            * Despite these differences, the time and space complexity of the Smith-Waterman algorithm remain the same as that of the Needleman-Wunsch algorithm. It should be noted that most of the code in this function is identical to that in the get_alignment function of the NeedlemanWunsch class.
        """

        # Lengths of strings str1 and str2, respectively.
        len1 = len(str1)
        len2 = len(str2)

        # Initialize the score matrix.
        score_matrix = np.zeros((len1 + 1, len2 + 1))

        # Initialize the first row and column of the score matrix.
        # This time the first row and column are initialized to 0.

        # Dynamic programming solution (Needleman-Wunsch algorithm):
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                # Get the scores of the three possible paths.
                match_score = score_matrix[i - 1, j - 1] + \
                    self.get_match_weight(str1[i - 1], str2[j - 1])
                delete_score = score_matrix[i - 1, j] + \
                    self.get_gap_weight(str1[i - 1])
                insert_score = score_matrix[i, j - 1] + \
                    self.get_gap_weight(str2[j - 1])

                # Get the maximum score.
                # Note that this is the only difference between the Smith-Waterman algorithm and the Needleman-Wunsch algorithm.
                # The max function is replaced by the max function with 0 as the default value.
                max_score = max(match_score, delete_score, insert_score, 0.)

                # Fill the score matrix.
                score_matrix[i, j] = max_score

        # Get the alignment.
        backtrack_result = self.backtrack(
            score_matrix,
            str1,
            str2,
            return_indices=return_indices,
        )

        # Return alignment optionally with score matrix.
        ret = backtrack_result

        if return_score_matrix:
            ret = ret._replace(score_matrix=score_matrix)

        return ret
