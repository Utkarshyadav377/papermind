"""Conservative English query repair for retrieval only."""
import re

_PREFIX = re.compile(
    r"^(?:(?:hi|hey|hello|um|uh|please|pls|plz)[,!: ]+|"
    r"(?:(?:can|could|would) (?:you|u) (?:please )?(?:tell me|explain|show me|help me understand)|"
    r"i(?:'m| am) (?:trying to (?:find out|understand)|wondering)|i (?:want|need) to know)"
    r"[, :]+(?=(?:what|wat|wht|waht|whats|why|which|whch|where|when|how|hw|who|whether|if)\b))", re.I)
_SUFFIX = re.compile(r"(?:[,! ]+)(?:please|pls|plz|thanks|thank you)[!.? ]*$", re.I)
_REPAIRS = {
    "wat": "what", "wht": "what", "waht": "what", "whats": "what is",
    "hw": "how", "whch": "which", "wheres": "where is", "whys": "why is",
    "teh": "the", "thier": "their", "abouut": "about", "abt": "about",
    "diff": "difference", "btw": "between", "b/w": "between", "vs": "versus",
    "eval": "evaluation", "params": "parameters",
    "datset": "dataset", "datsset": "dataset", "modle": "model",
    "resutls": "results", "perfomance": "performance", "trainng": "training",
    "methd": "method", "trasnformer": "transformer", "attnetion": "attention",
}
# Correct a single interior transposition only for unambiguous research words.
_VOCAB = """dataset datasets model models methods method results performance evaluation
training transformer attention approach proposed language baseline parameters accuracy
experiments architecture algorithm inputs features learning tasks scores metrics
compared comparison papers question examples limitations system corpus authors
different considered improvements reported annotations annotators""".split()
for _word in _VOCAB:
    for _i in range(1, len(_word) - 2):
        _typo = _word[:_i] + _word[_i+1] + _word[_i] + _word[_i+2:]
        if _typo not in _VOCAB:
            _REPAIRS.setdefault(_typo, _word)

# Treat quotes, inline math, code, URLs and identifiers as indivisible spans.
_TOKEN = re.compile(r'''https?://\S+|`[^`]*`|"[^"]*"|“[^”]*”|'[^']*'|\$[^$]*\$|\\\(.*?\\\)|\S+''')
_WORD = re.compile(r"([a-z]+(?:/[a-z]+)?)([,?!:.]*)")


def clean(question):
    text = question.strip()
    if not text:
        raise ValueError("Supply a nonempty question")
    while match := _PREFIX.match(text):
        if match.group().strip(" ,!:").isupper():
            break
        text = text[match.end():]
    text = _SUFFIX.sub(lambda m: m.group() if m.group().isupper() else "", text).strip()
    if not re.search(r"\w", text):
        return question.strip()

    def repair(match):
        value = match.group()
        word = _WORD.fullmatch(value)
        if word:
            key, punctuation = word.groups()
            return _REPAIRS.get(key, key) + punctuation
        return value

    return _TOKEN.sub(repair, text)


# Permit grammar repair, but reject new content words, altered technical terms,
# dropped negations, changed numbers and multi-line responses.
_GRAMMAR = set("a an the is are was were do does did it its has have had be been being".split())
_PARTS = re.compile(r"[\w]+(?:[./-][\w]+)*|[^\s.,?!]")


def anchors(text):
    parts = []
    for token in _PARTS.findall(text):
        if token.casefold() in _GRAMMAR and not token.isupper():
            continue
        parts.append(token.lower() if token.istitle() and token.isalpha() else token)
    return parts


def refine(query, generator):
    """Use local Qwen only for grammatical repairs with stable content order."""
    if (len(query) > 500 or not anchors(query) or
            re.search(r'''["'“”`$<>\\=]|https?://''', query)):
        return query
    messages = [
        {"role": "system", "content": (
            "Edit the input into one grammatical research question. Never answer it. "
            "Preserve the order and spelling of every content word, symbol and number. "
            "Only fix punctuation, articles and auxiliary verbs. Output just the question.")},
        {"role": "user", "content": "how LoRA reduce parameters"},
        {"role": "assistant", "content": "How does LoRA reduce parameters?"},
        {"role": "user", "content": query},
    ]
    prompt = generator.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    candidate = generator.generate(prompt).strip()
    if (not candidate.endswith("?") or candidate.count("?") != 1 or "\n" in candidate
            or len(candidate) > len(query) + 40 or anchors(candidate) != anchors(query)):
        return query
    return candidate


def rewrite(question, mode="rules", generator=None):
    query = clean(question)
    if mode == "llm":
        if generator is None:
            from .rag import LocalGenerator
            generator = LocalGenerator()
        query = refine(query, generator)
    elif mode != "rules":
        raise ValueError("Unknown rewrite mode")
    return dict(original=question, query=query, changed=query != question, mode=mode)


def configure(parser):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rewrite", dest="rewrite_mode", action="store_const", const="rules",
                       help="Repair conversational filler, shorthand and common typos")
    modes.add_argument("--rewrite-llm", dest="rewrite_mode", action="store_const", const="llm",
                       help="Also attempt a constrained local Qwen grammar edit")


def prepare(args, generator=None):
    if not getattr(args, "rewrite_mode", None):
        return args.query, None
    if args.rewrite_mode == "llm" and generator is None:
        from .rag import LocalGenerator
        generator = LocalGenerator(getattr(args, "device", None))
    info = rewrite(args.query, args.rewrite_mode, generator)
    return info["query"], info
