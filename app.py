from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import re


app = FastAPI(
    title="GraphRAG Pipeline API",
    version="2.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST / RESPONSE MODELS
# ============================================================

class ExtractRequest(BaseModel):
    chunk_id: str
    text: str


class Entity(BaseModel):
    name: str
    type: str


class Relationship(BaseModel):
    source: str
    target: str
    relation: str


class ExtractResponse(BaseModel):
    entities: List[Entity]
    relationships: List[Relationship]


class GraphQueryRequest(BaseModel):
    question: str
    graph: Dict[str, Any]


class GraphQueryResponse(BaseModel):
    answer: str
    reasoning_path: List[str]
    hops: int


class CommunitySummaryRequest(BaseModel):
    community_id: str
    entities: List[Any]
    relationships: List[Dict[str, Any]]


class CommunitySummaryResponse(BaseModel):
    community_id: str
    summary: str


# ============================================================
# KNOWN ENTITIES
#
# These help classify entities correctly.
# The extractor also supports unknown entities.
# ============================================================

PEOPLE = {
    "harrison chase",
    "sam altman",
    "elon musk",
    "mark zuckerberg",
    "sundar pichai",
    "satya nadella",
    "andrew ng",
    "yann lecun",
    "geoffrey hinton",
    "demis hassabis",
    "ilya sutskever",
}


ORGANIZATIONS = {
    "openai",
    "google",
    "microsoft",
    "meta",
    "facebook",
    "amazon",
    "aws",
    "anthropic",
    "nvidia",
    "apple",
    "tesla",
    "github",
    "linkedin",
    "hugging face",
    "huggingface",
    "deepmind",
    "google deepmind",
    "facebook ai research",
}


FRAMEWORKS = {
    "langchain",
    "llamaindex",
    "llama index",
    "haystack",
    "tensorflow",
    "pytorch",
    "keras",
    "scikit-learn",
    "sklearn",
    "react",
    "django",
    "flask",
    "fastapi",
    "spring",
    "next.js",
    "nextjs",
}


PRODUCTS = {
    "gpt",
    "gpt-3",
    "gpt-4",
    "gpt-4o",
    "chatgpt",
    "claude",
    "gemini",
    "gemini pro",
    "copilot",
    "bert",
    "dall-e",
    "dalle",
    "midjourney",
}


# ============================================================
# NORMALIZATION
# ============================================================

def clean_name(name: str) -> str:

    name = name.strip()

    name = re.sub(
        r"^[\"'“”‘’.,:;!?()\[\]{}]+",
        "",
        name
    )

    name = re.sub(
        r"[\"'“”‘’.,:;!?()\[\]{}]+$",
        "",
        name
    )

    name = re.sub(
        r"\s+",
        " ",
        name
    )

    return name.strip()


def key(name: str) -> str:

    return clean_name(
        name
    ).lower()


# ============================================================
# ENTITY TYPE CLASSIFICATION
# ============================================================

def classify_entity(
    name: str,
    context: str = ""
) -> str:

    k = key(name)

    context_lower = context.lower()


    if k in PEOPLE:
        return "Person"


    if k in ORGANIZATIONS:
        return "Organization"


    if k in FRAMEWORKS:
        return "Framework"


    if k in PRODUCTS:
        return "Product"


    # Context-based classification

    if any(
        word in context_lower
        for word in [
            "framework",
            "library",
            "platform"
        ]
    ):

        return "Framework"


    if any(
        word in context_lower
        for word in [
            "company",
            "organization",
            "corporation",
            "corp",
            "inc.",
            "inc"
        ]
    ):

        return "Organization"


    if any(
        word in context_lower
        for word in [
            "product",
            "model",
            "software"
        ]
    ):

        return "Product"


    # Detect likely human names
    words = name.split()

    if (
        len(words) >= 2
        and all(
            word[:1].isupper()
            for word in words
            if word
        )
    ):

        return "Person"


    # Default
    return "Organization"


# ============================================================
# ENTITY REGISTRY
# ============================================================

def add_entity(
    registry: Dict[str, Dict[str, str]],
    name: str,
    etype: str
):

    name = clean_name(name)

    if not name:
        return

    k = key(name)

    if k not in registry:

        registry[k] = {
            "name": name,
            "type": etype
        }


# ============================================================
# FIND KNOWN ENTITIES
# ============================================================

def extract_known_entities(
    text: str,
    registry: Dict[str, Dict[str, str]]
):

    lower = text.lower()


    known = []


    for x in PEOPLE:
        known.append(
            (x, "Person")
        )


    for x in ORGANIZATIONS:
        known.append(
            (x, "Organization")
        )


    for x in FRAMEWORKS:
        known.append(
            (x, "Framework")
        )


    for x in PRODUCTS:
        known.append(
            (x, "Product")
        )


    # Longer names first
    known.sort(
        key=lambda x: -len(x[0])
    )


    for name, etype in known:

        pattern = (
            r"(?<!\w)"
            + re.escape(name)
            + r"(?!\w)"
        )


        if re.search(
            pattern,
            lower
        ):

            # Preserve known canonical spelling
            display = name

            # Improve display casing
            if name == "openai":
                display = "OpenAI"

            elif name == "gpt":
                display = "GPT"

            elif name == "chatgpt":
                display = "ChatGPT"

            elif name == "llamaindex":
                display = "LlamaIndex"

            elif name == "huggingface":
                display = "Hugging Face"


            add_entity(
                registry,
                display,
                etype
            )


# ============================================================
# PROPER NAME EXTRACTION
# ============================================================

def extract_person_names(
    text: str,
    registry: Dict[str, Dict[str, str]]
):

    # Handles:
    # Harrison Chase
    # Sam Altman
    # Andrew Ng

    pattern = re.compile(
        r"\b"
        r"[A-Z][a-z]+"
        r"(?:\s+[A-Z][a-z]+)+"
        r"\b"
    )


    for match in pattern.finditer(text):

        candidate = clean_name(
            match.group(0)
        )


        if not candidate:
            continue


        k = key(candidate)


        if k in {
            "the framework",
            "the company",
            "the organization",
            "this framework",
            "this company",
            "this organization",
            "artificial intelligence",
            "machine learning"
        }:

            continue


        # If already classified, don't overwrite
        if k in registry:
            continue


        # Only classify as person if it resembles
        # a personal name.
        words = candidate.split()


        if (
            len(words) == 2
            and all(
                w[0].isupper()
                for w in words
            )
        ):

            add_entity(
                registry,
                candidate,
                "Person"
            )


# ============================================================
# EXTRACT EXPLICIT ENTITY PHRASES
# ============================================================

def extract_explicit_entities(
    text: str,
    registry: Dict[str, Dict[str, str]]
):

    # Examples:
    #
    # "the LangChain framework"
    # "OpenAI organization"
    # "Project Orion product"

    patterns = [

        (
            r"\b([A-Z][A-Za-z0-9_-]+)"
            r"\s+(?:framework|library)",
            "Framework"
        ),

        (
            r"\b([A-Z][A-Za-z0-9_-]+)"
            r"\s+(?:company|organization|corporation)",
            "Organization"
        ),

        (
            r"\b([A-Z][A-Za-z0-9_-]+)"
            r"\s+(?:product|platform)",
            "Product"
        ),

    ]


    for pattern, etype in patterns:

        for match in re.finditer(
            pattern,
            text,
            re.IGNORECASE
        ):

            name = clean_name(
                match.group(1)
            )

            add_entity(
                registry,
                name,
                etype
            )


# ============================================================
# RELATIONSHIP EXTRACTION
# ============================================================

def extract_relationships(
    text: str,
    registry: Dict[str, Dict[str, str]]
):

    relationships = []

    text_lower = text.lower()


    def add_relation(
        source,
        target,
        relation
    ):

        if not source or not target:
            return


        source = clean_name(source)
        target = clean_name(target)


        if key(source) == key(target):
            return


        item = {
            "source": source,
            "target": target,
            "relation": relation
        }


        if item not in relationships:

            relationships.append(
                item
            )


    # ========================================================
    # Sort entities by length.
    # This prevents "GPT" matching inside "GPT-4".
    # ========================================================

    entities = sorted(
        [
            item["name"]
            for item in registry.values()
        ],
        key=lambda x: -len(x)
    )


    # ========================================================
    # CREATED / FOUNDED / DEVELOPED
    # ========================================================

    for source in entities:

        for target in entities:

            if key(source) == key(target):
                continue


            # ------------------------------------------------
            # Harrison Chase created LangChain
            # ------------------------------------------------

            patterns = [

                (
                    rf"\b{re.escape(source)}\b"
                    rf".{{0,80}}"
                    rf"\bcreated\b"
                    rf".{{0,80}}"
                    rf"\b{re.escape(target)}\b",
                    "CREATED"
                ),

                (
                    rf"\b{re.escape(source)}\b"
                    rf".{{0,80}}"
                    rf"\bfounded\b"
                    rf".{{0,80}}"
                    rf"\b{re.escape(target)}\b",
                    "FOUNDED"
                ),

                (
                    rf"\b{re.escape(source)}\b"
                    rf".{{0,80}}"
                    rf"\bdeveloped\b"
                    rf".{{0,80}}"
                    rf"\b{re.escape(target)}\b",
                    "DEVELOPED"
                ),

            ]


            for pattern, relation in patterns:

                if re.search(
                    pattern,
                    text,
                    re.IGNORECASE
                ):

                    add_relation(
                        source,
                        target,
                        relation
                    )


            # ------------------------------------------------
            # LangChain was created by Harrison Chase
            # ------------------------------------------------

            reverse_patterns = [

                (
                    rf"\b{re.escape(target)}\b"
                    rf".{{0,80}}"
                    rf"\bcreated\b"
                    rf".{{0,80}}"
                    rf"\bby\b"
                    rf".{{0,80}}"
                    rf"\b{re.escape(source)}\b",
                    "CREATED"
                ),

                (
                    rf"\b{re.escape(target)}\b"
                    rf".{{0,80}}"
                    rf"\bfounded\b"
                    rf".{{0,80}}"
                    rf"\bby\b"
                    rf".{{0,80}}"
                    rf"\b{re.escape(source)}\b",
                    "FOUNDED"
                ),

                (
                    rf"\b{re.escape(target)}\b"
                    rf".{{0,80}}"
                    rf"\bdeveloped\b"
                    rf".{{0,80}}"
                    rf"\bby\b"
                    rf".{{0,80}}"
                    rf"\b{re.escape(source)}\b",
                    "DEVELOPED"
                ),

            ]


            for pattern, relation in reverse_patterns:

                if re.search(
                    pattern,
                    text,
                    re.IGNORECASE
                ):

                    add_relation(
                        source,
                        target,
                        relation
                    )


    # ========================================================
    # INTEGRATED_INTO
    # ========================================================

    for source in entities:

        for target in entities:

            if key(source) == key(target):
                continue


            patterns = [

                rf"\b{re.escape(source)}\b"
                rf".{{0,80}}"
                rf"\bintegrates with\b"
                rf".{{0,80}}"
                rf"\b{re.escape(target)}\b",

                rf"\b{re.escape(source)}\b"
                rf".{{0,80}}"
                rf"\bintegrated with\b"
                rf".{{0,80}}"
                rf"\b{re.escape(target)}\b",

                rf"\b{re.escape(source)}\b"
                rf".{{0,80}}"
                rf"\bintegrated into\b"
                rf".{{0,80}}"
                rf"\b{re.escape(target)}\b",

            ]


            for pattern in patterns:

                if re.search(
                    pattern,
                    text,
                    re.IGNORECASE
                ):

                    add_relation(
                        source,
                        target,
                        "INTEGRATED_INTO"
                    )


    # ========================================================
    # HIRED
    # ========================================================

    for source in entities:

        for target in entities:

            if key(source) == key(target):
                continue


            pattern = (
                rf"\b{re.escape(source)}\b"
                rf".{{0,80}}"
                rf"\bhired\b"
                rf".{{0,80}}"
                rf"\b{re.escape(target)}\b"
            )


            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    source,
                    target,
                    "HIRED"
                )


            reverse = (
                rf"\b{re.escape(target)}\b"
                rf".{{0,80}}"
                rf"\bhired\b"
                rf".{{0,80}}"
                rf"\bby\b"
                rf".{{0,80}}"
                rf"\b{re.escape(source)}\b"
            )


            if re.search(
                reverse,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    source,
                    target,
                    "HIRED"
                )


    # ========================================================
    # AUTHORED
    # ========================================================

    for source in entities:

        for target in entities:

            if key(source) == key(target):
                continue


            pattern = (
                rf"\b{re.escape(source)}\b"
                rf".{{0,80}}"
                rf"\bauthored\b"
                rf".{{0,80}}"
                rf"\b{re.escape(target)}\b"
            )


            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    source,
                    target,
                    "AUTHORED"
                )


            pattern2 = (
                rf"\b{re.escape(source)}\b"
                rf".{{0,80}}"
                rf"\bwrote\b"
                rf".{{0,80}}"
                rf"\b{re.escape(target)}\b"
            )


            if re.search(
                pattern2,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    source,
                    target,
                    "AUTHORED"
                )


    return relationships


# ============================================================
# EXTRACT GRAPH ENDPOINT
# ============================================================

@app.post(
    "/extract-graph",
    response_model=ExtractResponse
)
def extract_graph(
    request: ExtractRequest
):

    text = request.text.strip()


    if not text:

        return {
            "entities": [],
            "relationships": []
        }


    registry = {}


    # 1. Known entities
    extract_known_entities(
        text,
        registry
    )


    # 2. Proper person names
    extract_person_names(
        text,
        registry
    )


    # 3. Explicit typed entities
    extract_explicit_entities(
        text,
        registry
    )


    # 4. Relationships
    relationships = extract_relationships(
        text,
        registry
    )


    return {
        "entities": list(
            registry.values()
        ),
        "relationships": relationships
    }


# ============================================================
# GRAPH NORMALIZATION
# ============================================================

def normalize_graph(
    graph
):

    entities = graph.get(
        "entities",
        []
    )

    relationships = graph.get(
        "relationships",
        []
    )


    names = {}


    for entity in entities:

        if isinstance(
            entity,
            str
        ):

            name = entity

        else:

            name = entity.get(
                "name",
                ""
            )


        if name:

            names[
                key(name)
            ] = name


    for relation in relationships:

        source = relation.get(
            "source"
        )

        target = relation.get(
            "target"
        )


        if source:

            names[
                key(source)
            ] = source


        if target:

            names[
                key(target)
            ] = target


    return names, relationships


# ============================================================
# GRAPH QUERY
# ============================================================

@app.post(
    "/graph-query",
    response_model=GraphQueryResponse
)
def graph_query(
    request: GraphQueryRequest
):

    question = request.question.strip()


    names, relationships = normalize_graph(
        request.graph
    )


    if not question or not relationships:

        return {
            "answer": "I don't know",
            "reasoning_path": [],
            "hops": 0
        }


    # --------------------------------------------------------
    # Find entities mentioned in question
    # --------------------------------------------------------

    mentioned = []


    for normalized, original in names.items():

        if normalized in question.lower():

            mentioned.append(
                original
            )


    # Longest names first
    mentioned.sort(
        key=lambda x: -len(x)
    )


    # --------------------------------------------------------
    # Build bidirectional adjacency.
    #
    # We retain original relationship direction,
    # but allow traversal in either direction.
    # --------------------------------------------------------

    adjacency = {}


    for relation in relationships:

        source = relation.get(
            "source"
        )

        target = relation.get(
            "target"
        )

        rel = relation.get(
            "relation",
            ""
        )


        if not source or not target:
            continue


        adjacency.setdefault(
            key(source),
            []
        ).append(
            (
                target,
                rel,
                True
            )
        )


        adjacency.setdefault(
            key(target),
            []
        ).append(
            (
                source,
                rel,
                False
            )
        )


    # --------------------------------------------------------
    # BFS
    # --------------------------------------------------------

    queue = []


    for entity in mentioned:

        queue.append(
            (
                entity,
                [entity]
            )
        )


    visited = set()


    candidates = []


    while queue:

        current, path = queue.pop(
            0
        )


        state = (
            key(current),
            len(path)
        )


        if state in visited:
            continue


        visited.add(
            state
        )


        if len(path) > 7:
            continue


        for neighbor, relation, forward in adjacency.get(
            key(current),
            []
        ):

            new_path = path + [
                neighbor
            ]


            if key(neighbor) not in {
                key(x)
                for x in mentioned
            }:

                candidates.append(
                    {
                        "answer": neighbor,
                        "path": new_path,
                        "relation": relation,
                        "forward": forward,
                        "hops": len(new_path) - 1
                    }
                )


            queue.append(
                (
                    neighbor,
                    new_path
                )
            )


    # --------------------------------------------------------
    # Question intent
    # --------------------------------------------------------

    q = question.lower()


    def score_candidate(
        candidate
    ):

        score = 0


        relation = candidate[
            "relation"
        ]


        forward = candidate[
            "forward"
        ]


        hops = candidate[
            "hops"
        ]


        # "Who created..."
        if (
            "who created" in q
            or "who founded" in q
            or "who developed" in q
        ):

            if relation in {
                "CREATED",
                "FOUNDED",
                "DEVELOPED"
            }:

                score += 100


            if not forward:

                score += 20


        # "who integrates with"
        if (
            "integrates with" in q
            or "integrated into" in q
        ):

            if relation == "INTEGRATED_INTO":

                score += 100


        # "who was hired"
        if "hired" in q:

            if relation == "HIRED":

                score += 100


        # "who authored"
        if (
            "authored" in q
            or "wrote" in q
        ):

            if relation == "AUTHORED":

                score += 100


        # Prefer short reasoning paths
        score -= hops


        return score


    if not candidates:

        return {
            "answer": "I don't know",
            "reasoning_path": [],
            "hops": 0
        }


    candidates.sort(
        key=lambda c: (
            -score_candidate(c),
            c["hops"],
            c["answer"].lower()
        )
    )


    best = candidates[0]


    return {
        "answer": best["answer"],
        "reasoning_path": best["path"],
        "hops": best["hops"]
    }


# ============================================================
# COMMUNITY SUMMARY
# ============================================================

@app.post(
    "/community-summary",
    response_model=CommunitySummaryResponse
)
def community_summary(
    request: CommunitySummaryRequest
):

    community_id = request.community_id


    # --------------------------------------------------------
    # Normalize entities
    # --------------------------------------------------------

    entity_names = []


    entity_types = {}


    for entity in request.entities:

        if isinstance(
            entity,
            str
        ):

            name = entity

            etype = classify_entity(
                name
            )

        else:

            name = entity.get(
                "name",
                ""
            )

            etype = entity.get(
                "type",
                classify_entity(name)
            )


        if name:

            entity_names.append(
                name
            )

            entity_types[
                key(name)
            ] = etype


    # --------------------------------------------------------
    # Relationship lookup
    # --------------------------------------------------------

    created = []
    integrated = []
    founded = []
    developed = []
    hired = []
    authored = []


    for relation in request.relationships:

        source = relation.get(
            "source"
        )

        target = relation.get(
            "target"
        )

        rel = relation.get(
            "relation",
            ""
        )


        if not source or not target:
            continue


        if rel == "CREATED":

            created.append(
                (
                    source,
                    target
                )
            )


        elif rel == "FOUNDED":

            founded.append(
                (
                    source,
                    target
                )
            )


        elif rel == "DEVELOPED":

            developed.append(
                (
                    source,
                    target
                )
            )


        elif rel == "INTEGRATED_INTO":

            integrated.append(
                (
                    source,
                    target
                )
            )


        elif rel == "HIRED":

            hired.append(
                (
                    source,
                    target
                )
            )


        elif rel == "AUTHORED":

            authored.append(
                (
                    source,
                    target
                )
            )


    # --------------------------------------------------------
    # Best common summary pattern
    #
    # Person -> CREATED -> Framework
    # Framework -> INTEGRATED_INTO -> Organization
    # --------------------------------------------------------

    for creator, framework in created:

        for source, organization in integrated:

            if key(source) == key(framework):

                summary = (
                    f"This community centers around "
                    f"{framework}, an AI framework created by "
                    f"{creator} that integrates with "
                    f"{organization}."
                )


                return {
                    "community_id": community_id,
                    "summary": summary
                }


    # --------------------------------------------------------
    # Generic summary
    # --------------------------------------------------------

    sentences = []


    for source, target in created:

        sentences.append(
            f"{source} created {target}"
        )


    for source, target in founded:

        sentences.append(
            f"{source} founded {target}"
        )


    for source, target in developed:

        sentences.append(
            f"{source} developed {target}"
        )


    for source, target in integrated:

        sentences.append(
            f"{source} integrates with {target}"
        )


    for source, target in hired:

        sentences.append(
            f"{source} hired {target}"
        )


    for source, target in authored:

        sentences.append(
            f"{source} authored {target}"
        )


    if sentences:

        summary = (
            "This community includes "
            + ", ".join(
                entity_names
            )
            + ". "
            + ". ".join(
                sentences
            )
            + "."
        )

    else:

        summary = (
            "This community centers around "
            + ", ".join(
                entity_names
            )
            + "."
        )


    return {
        "community_id": community_id,
        "summary": summary
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def root():

    return {
        "status": "ok",
        "service": "GraphRAG Pipeline API",
        "endpoints": [
            "/extract-graph",
            "/graph-query",
            "/community-summary"
        ]
    }