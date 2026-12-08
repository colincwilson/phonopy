# Convenience functions operating on a string or collection of strings:
# squish, split/tokenize, add/remove delimiters, remove punctuation, etc.
# todo: func to remove punctuation
# todo: mirror str_util.R

import re
import itertools
import string
import polars as pl
import unicodedata
from phonopy import config as phon_config
from collections import Counter

punc = string.punctuation
smart_punc = '“”‘’'
punc = punc + smart_punc
punc_regexp = r"[" + re.escape(punc) + r"]"

diacritic_regexp = \
    "[\u0300-\u033B\u033D-\u036F\u02B0-\u02B8\u02C0\u02C1\u02DE\u207F]"

collection_types = (list, set, tuple)  # disjunctive type


def str_squish(word):
    """
    Collapse consecutive whitespace chars to single space,
    remove leading/trailing spaces.
    see: https://stringr.tidyverse.org/reference/str_trim.html
    """
    if isinstance(word, collection_types):
        return [str_squish(w) for w in word]
    ret = re.sub(r"\s+", " ", word)
    ret = ret.strip()
    return ret


def str_split(word, segs=None, regexp=None):
    """
    Separate segments in word with spaces, optionally using
    alphabet (list of segments) or regexp (segment disjunction).
    # see: torchtext.data.functional.simple_space_split
    """
    if segs is not None:
        # Longer segments take priority.
        segs.sort(key=lambda x: len(x), reverse=True)
        regexp = "(" + "|".join(segs) + ")"

    if regexp is None:
        regexp = "(.)"

    if isinstance(word, collection_types):
        return [str_split(w, segs, regexp) for w in word]

    ret = re.sub(regexp, "\\1 ", word)
    ret = str_squish(ret)
    return ret


# Alias.
# todo: remove str_sep
str_tokenize = str_sep = str_split


def ipa_split(word):
    """
    Separate IPA segments in word with spaces.
    """
    if isinstance(word, collection_types):
        return [ipa_split(w) for w in word]
    ret = re.sub(r"([^\s])", "\\1 ", word)
    ret = re.sub(f" ({diacritic_regexp})", "\\1", ret)
    ret = re.sub(" ([ː:])", "\\1", ret)
    ret = str_squish(ret)
    return ret


# Alias.
ipa_tokenize = ipa_split


def str_list(word, sep=" "):
    """
    Convert string to list of segments.
    """
    if isinstance(word, collection_types):
        return [str2list(w, sep) for w in word]
    if sep is None or sep == "":
        ret = list(word)
    else:
        ret = word.split(sep)
    return ret


def add_delim(word, edge="both", iostring=False):
    """
    Add begin/end delimiters to space-separated string.
    """
    if isinstance(word, collection_types):
        return [add_delim(w, edge, iostring) for w in word]
    bos = phon_config.bos
    eos = phon_config.eos
    if iostring:
        bos = f"{bos}:{bos}"
        eos = f"{eos}:{eos}"
    if edge == "begin":
        ret = f"{bos} {word}"
    elif edge == "end":
        ret = f"{word} {eos}"
    else:  # default
        ret = f"{bos} {word} {eos}"
    return ret


# Alias.
str_delim = delim = add_delim


def remove_delim(word):
    """
    Remove begin/end delimiters.
    """
    if isinstance(word, collection_types):
        return [remove_delim(w) for w in word]
    bos = phon_config.bos
    eos = phon_config.eos
    ret = word
    # Remove from iostring.
    ret = re.sub(f"{bos}:{bos}", "", ret)
    ret = re.sub(f"{eos}:{eos}", "", ret)
    # Remove from istring or ostring.
    ret = re.sub(f"{bos}", "", ret)
    ret = re.sub(f"{eos}", "", ret)
    ret = str_squish(ret)
    return ret


# Alias.
str_undelim = undelim = remove_delim


def remove_epsilon(word):
    """
    Remove epsilons.
    """
    if isinstance(word, collection_types):
        return [remove_epsilon(w) for w in word]
    epsilon = phon_config.epsilon
    ret = word
    # Remove from iostring.
    ret = re.sub(f"{epsilon}:{epsilon}", "", ret)
    # Remove from istring or ostring.
    ret = re.sub(f"{epsilon}", "", ret)
    ret = str_squish(ret)
    return ret


def remove_segs(word, segs=None, regexp=None, sep=" "):
    """
    Remove designated segments.
    """
    if segs is None and regexp is None:
        return word
    if regexp is None:
        regexp = "(" + "|".join(segs) + ")"

    if isinstance(word, collection_types):
        return [remove(w, segs, regexp, sep) for w in word]

    ret = re.sub(regexp, "", word)
    ret = str_squish(ret)
    return ret


def remove_punc(word):
    """
    Remove punctuation from word.
    todo: sep argument
    """
    if isinstance(word, collection_types):
        return [remove_punc(w) for w in word]
    ret = re.sub(punc_regexp, "", word)
    ret = str_squish(ret)
    return ret


def str_pad(word, n=1, sep=" ", pad=None, edge="end"):
    """
    Pad string up to length n at designated edge.
    """
    if isinstance(word, collection_types):
        return [str_pad(w, n, sep, pad, edge) for w in word]
    if word is None:
        word = ""
    ret = word.split(sep) if sep != "" else list(word)
    if pad is None:
        pad = phon_config.epsilon
    if len(ret) < n:
        padding = [pad] * (n - len(ret))
        if edge == "end":
            ret = ret + padding
        elif edge == "begin":
            ret = padding + ret
    ret = sep.join(ret)
    return ret


def str_pad2(input_, output_=None, sep=" ", pad=None, edge="end"):
    """
    Pad input/output strings to same length.
    todo: combine with str_pad, making n argument optional
    """
    if isinstance(input_, collection_types):
        if output_:
            pairs = zip(input_, output_)
        else:
            pairs = input_  # assume pre-zipped
        return [str_pad2(x, y, sep, pad, edge) for (x, y) in pairs]

    if input_ is None:
        input_ = ""
    if output_ is None:
        output_ = ""

    n_input = len(input_.split(sep)) if sep != "" else len(input_)
    n_output = len(output_.split(sep)) if sep != "" else len(output_)

    if n_input < n_output:
        input_ = str_pad(input_, n_output, sep, pad, edge)
    if n_input > n_output:
        output_ = str_pad(output_, n_input, sep, pad, edge)
    return (input_, output_)


def str_replace(word, reps={}):
    """
    Apply dictionary of replacements to string(s).
    """
    if isinstance(word, collection_types):
        return [str_replace(w, reps) for w in word]
    ret = word
    # Longer replacements (by key / input string) take priority.
    reps = dict(sorted(reps.items(), reverse=True))
    for s, r in reps.items():
        ret = re.sub(s, r, ret)
    return ret


def str_subs(word, subs={}, sep=" "):
    """
    Change transcription by applying dictionary of
    substitutions to string(s).
    note: handles deterministic substitutions only.
    note: alternative to native str.maketrans / 
    str.translate for space-separated segment sequences.
    """
    if isinstance(word, collection_types):
        return [str_subs(w, subs, sep) for w in word]
    if sep is None:
        sep = ""
    ret = word.split(sep) if sep else word

    # Longer substitutions (by key / input string) take priority.
    subs = dict(sorted(subs.items(), reverse=True))
    for s, r in subs.items():
        ret = [subs[x] if x in subs else x for x in ret]
    ret = sep.join(ret)
    ret = str_squish(ret)
    return ret


# Alias.
retranscribe = str_subs

# # # # # # # # # #
# Phonological pseudo-regexps.
# todo: replace with equiv. wyfst functions


def combos(s):
    """
    Convert string representations of phonological sets
    (e.g., set of acceptable onsets) to list of tuples.
    Ex. combos("(k|g) (r|l|w)") => [(k,r), (k,l), ... (g,w)])
    """
    if isinstance(s, collection_types):
        return [tuple(x.split(" ")) for x in s]
    parts = s.split(" ")
    parts = [str_squish(re.sub("[()]", "", part)) for part in parts]
    parts = [part.split("|") for part in parts]
    ret = itertools.product(*parts)
    ret = map(lambda x: tuple(x), ret)
    ret = list(dict.fromkeys(ret))
    return ret


# # # # # # # # # #
# Standardize IPA unicode.
def standardize_segments(word):
    """
    Standardize segments in word (incl. single segment)
    or collection of words. Partial implementation:
    no script g, no tiebars, standard diacritics, ....
    """
    if isinstance(word, collection_types):
        return [standardize_segments(w) for w in word]
    word = unicodedata.normalize("NFC", word)
    ipa_substitutions = { \
        "\u0261": "g", "ɡ": "g", "ɡ": "g", "ɐ": "a", "͡": ""}
    # note: /ɐ/ not in Hayes feature chart (uses /a/ instead for mid low)
    word_out = word
    for (s, r) in ipa_substitutions.items():
        word_out = re.sub(s, r, word_out)
    word_out = standardize_diacritics(word_out)
    return word_out


# Alias.
def str_standardize(word):
    return standardize_segments(word)


def standardize_diacritics(word, sep=" "):
    """
    Standardize diacritics in word (incl. single segment)
    or collection of words. Partial implementation: nasalization.
    """
    # Process collection of words.
    if isinstance(word, collection_types):
        ret = [standardize_diacritics(w, sep) for w in word]
        return ret

    # Nasalization: replace standalone tilde (U+007E) and modifier tilde (U+02DC) with combining tilde (U+0303).
    word = word.replace("\u007E", "\u0303").replace("\u02DC", "\u0303")
    return word

    # # Process each segment in one word.
    # segs = x.split(sep) if sep != "" else x
    # if isinstance(segs, collection_types):
    #     ret = [standardize_diacritics(seg, sep="") for seg in segs]
    #     ret = sep.join(ret)
    #     return ret

    # # Process one segment.
    # # print(list(segs), "->", list(seg_))
    # # Nasalization: replace standalone tilde (U+007E) and modifier tilde (U+02DC) with combining tilde (U+0303).
    # seg_ = seg_ \
    #     .replace("\u007E", "\u0303") \
    #     .replace("\u02DC", "\u0303")
    # #seg = unicodedata.normalize("NFC", seg_)
    # return seg_


# # # # # # # # # #
# Position or correspondence indices.

digits = "0123456789-"
subscript_digits = "₀₁₂₃₄₅₆₇₈₉₋"
digit2subscript = str.maketrans(digits, subscript_digits)
subscript2digit = str.maketrans(subscript_digits, digits)


def str_index(word, skip=[], sep=" ", offset=0, subscript=True):
    """
    Add integer indices (numbered left-to-right)
    to end of segments in separated word(s).
    """
    if isinstance(word, collection_types):
        ret = [str_index(w, skip, sep, subscript) for w in word]
        return ret
    # Split.
    segs = word.split(sep) if sep != "" else word
    # Apply.
    use_skip = (skip is not None and len(skip) > 0)
    segs_idx = []
    idx = offset
    for seg in segs:
        if use_skip and seg in skip:
            segs_idx.append(seg)
            continue
        if subscript:
            segs_idx.append(f"{seg}{as_index(idx, subscript=True)}")
        else:
            segs_idx.append(f"{seg}_{idx}")
        idx += 1
    # Combine.
    ret = sep.join(segs_idx)
    return ret


def seg_index(seg, idx, subscript=True):
    """
    Add integer index to a segment.
    """
    if subscript:
        ret = f"{seg}{as_index(idx, subscript=True)}"
    else:
        ret = f"{seg}_{idx}"
    return ret


def str_deindex(word, sep=" ", subscript=True):
    """
    Remove integer indices from end of segments in 
    separated word(s).
    """
    if isinstance(word, collection_types):
        ret = [str_deindex(w, sep) for w in word]
        return ret
    # Split.
    segs = word.split(sep) if sep != "" else word
    # Apply.
    if subscript:
        segs = [re.sub(f"[{subscript_digits}]+$", "", seg) for seg in segs]
    else:
        segs = [re.sub(f"_[{digits}]+$", "", seg) for seg in segs]
    # Combine.
    ret = sep.join(segs)
    return ret


def seg_deindex(seg, subscript=True):
    """
    Remove integer index from a segment.
    """
    if subscript:
        ret = re.sub(f"[{subscript_digits}]+$", "", seg)
    else:
        ret = re.sub(f"_[{digits}]+$", "", seg)
    return ret


def to_index(idx, subscript=True):
    """ Convert integer to subscript index. """
    idx = str(idx)
    if not subscript:
        return idx
    # if not re.search(f"^[{digits}]+$", idx):
    #     return None
    ret = idx.translate(digit2subscript)
    return ret


def from_index(idx, subscript=True):
    """ Convert subscript index to integer. """
    if not subscript:
        return idx
    # if not re.search(f"^[{subscript_digits}]+$", idx):
    #     return None
    ret = idx.translate(subscript2digit)
    return ret


def get_index(seg, subscript=True):
    """ Get integer index from a segment. """
    if subscript:
        idx = re.search(f"[{subscript_digits}]+$", seg)
    else:
        idx = re.search(f"_[{digits}]+$", seg)
    if idx:
        idx = idx.group(0)
        if not subscript:
            idx = idx[1:]  # remove leading underscore
        return idx
    return None


# Alias.
ignore_indices = str_deindex
as_index = to_index

# def retranscribe_sep(x, subs, sep=" "):
#     """
#     Change transcription by applying dictionary of
#     substitutions to string(s) of separated segments.
#     """
#     if isinstance(x, list):
#         return [retranscribe_sep(xi, subs, sep) for xi in x]
#     y = x.split(sep)
#     y = [subs[yi] if yi in subs else yi for yi in y]
#     y = sep.join(y)
#     return y


# # # # # # # # # #
# Substrings / suffixes / prefixes of a string.
# todo: suffix/prefix lists and arrays
def substrings(word, sep=" "):
    """
    Get all non-empty substrings of a string or list of strings.
    Returns (substring, start_index, end_index) tuples.
    """
    if isinstance(word, collection_types):
        return [substring(w, start, end, sep) for w in word]
    segs = word.split(sep) if sep != "" else list(word)
    nseg = len(segs)
    ret = [(sep.join(segs[i:j]), i, j) for i in range(0, nseg) \
        for j in range(i + 1, nseg + 1) ]
    return ret


def prefixes(word, sep=" "):
    """
    Get all non-empty prefixes of a string or list of strings.
    Returns (substring, start_index, end_index) tuples where
    start_index is always 0.
    """
    if isinstance(word, collection_types):
        return [prefixes(w, sep) for w in word]
    segs = word.split(sep) if sep != "" else list(word)
    nseg = len(segs)
    ret = [(sep.join(segs[:i]), 0, i) for i in range(1, nseg + 1)]
    return ret


def suffixes(word, sep=" "):
    """
    Get all non-empty suffixes of a string or list of strings.
    Returns (substring, start_index, end_index) tuples where
    end_index is always the number of segments in the string.
    """
    if isinstance(word, collection_types):
        return [suffixes(w, sep) for w in word]
    segs = word.split(sep) if sep != "" else list(word)
    nseg = len(segs)
    ret = [(sep.join(segs[i:]), i, nseg) for i in range(nseg)]
    return ret


def lcp(x, y, prefix=True):
    """
    Longest common prefix (or suffix) of two segment sequences.
    """
    if x == y:
        return x
    if not prefix:
        x = x[::-1]
        y = y[::-1]
    n_x, n_y = len(x), len(y)
    n = max(n_x, n_y)
    for i in range(n + 1):
        if i >= n_x:
            match = x
            break
        if i >= n_y:
            match = y
            break
        if x[i] != y[i]:
            match = x[:i]
            break
    if not prefix:
        match = match[::-1]
    return match


# # # # # # # # # #
# Unigram / bigram types and frequencies.


def unigram_tokens(word, sep=" "):
    """
    Get unigram tokens from word(s).
    """
    if word is None:
        return []
    if isinstance(word, collection_types):
        toks = []
        for w in word:
            toks += unigram_tokens(w, sep)
        return toks
    try:
        if sep:
            toks = word.split(sep)
        else:
            toks = list(word)
    except Exception as e:
        #print(f"Error in unigram_tokens: {e} on word {word}")
        toks = []
    return toks


def unigrams(word, sep=" "):
    """
    Get unigram types and type frequencies from word(s).
    """
    ret = Counter()
    if isinstance(word, pl.Series):
        word = word.to_list()
    elif isinstance(word, str):
        word = [word]
    for w in word:
        ret.update(unigram_tokens(w, sep))
    ret = pl.DataFrame({ \
        "seg": ret.keys(),
        "freq": ret.values() })
    ret = ret.sort(by="freq", descending=True)
    return ret


# Alias.
get_segments = unigrams


def get_words(text, sep=" "):
    """
    Get words types and type frequencies from text(s).
    """
    ret = unigrams(text, sep)
    ret = ret.rename({"seg": "word"})
    return ret


def bigram_tokens(word, sep=" "):
    """
    Get bigram tokens from one word.
    """
    if word is None:
        return []
    if isinstance(word, collection_types):
        toks = []
        for w in word:
            toks += bigram_tokens(w, sep)
        return toks
    if sep:
        word = word.split(sep)
    toks = list(zip(word[:-1], word[1:]))
    return toks


def bigrams(word, sep=" "):
    """
    Get bigrams and their type frequencies from word(s).
    """
    ret = Counter()
    if isinstance(word, pl.Series):
        word = word.to_list()
    elif isinstance(word, str):
        word = [word]
    for w in word:
        ret.update(bigram_tokens(w, sep))
    ret = pl.DataFrame({ \
        "bigram": ret.keys(),
        "freq": ret.values() })
    ret = ret.sort(by="freq", descending=True)
    return ret


def gram_tokens(word, k=1, sep=" "):
    if k == 1:
        return unigram_tokens(word, sep)
    if k == 2:
        return bigram_tokens(word, sep)
    print("gram_tokens() not yet implemented for k > 2")
    return None


def grams(word, k=1, sep=" "):
    if k == 1:
        return unigrams(word, sep)
    if k == 2:
        return bigrams(word, sep)
    print(f"Nope: grams() not yet implemented for k={k} > 2.")
    return None


# # # # # # # # # #

if __name__ == "__main__":
    print(phon_config.bos, phon_config.eos, phon_config.epsilon)
    print(phon_config.eos)
    print(str_squish(" t  e s  t   "))
    print(str_split("cheek", segs=["ch", "ee", "k"]))
    print(str_split("cheek", regexp="(ch|ee|k)"))
    print(add_delim("test"))
    print(remove_segs("testing", segs="aeiou"))
    print(remove_punc("[(testing).!]?"))
    # Test diacritic standardization.
    x = "j̃ w̃ ĩ ũ ẽ õ ã ə̃".split(" ")
    print(f"Original: {x}")
    x_std = standardize_segments(x)
    print(f"Standardized: {x_std}")
    for (seg1, seg2) in zip(x, x_std):
        print(seg1 == seg2)
        print(f"{seg1!a} -> {seg2!a}")
