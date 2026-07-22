from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Tuple
import re


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="GraphRAG Pipeline API",
    version="1.0.0"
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
# MODELS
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
    entities: List[str]
    relationships: List[Dict[str, Any]]


class CommunitySummaryResponse(BaseModel):
    community_id: str
    summary: str


# ============================================================
# ENTITY / RELATIONSHIP KNOWLEDGE
# ============================================================

KNOWN_FRAMEWORKS = {
    "langchain",
    "llamaindex",
    "llamaindex",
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
    "rails",
    "next.js",
    "nextjs"
}


KNOWN_ORGANIZATIONS = {
    "openai",
    "google",
    "microsoft",
    "meta",
    "facebook",
    "amazon",
    "aws",
    "anthropic",
    "hugging face",
    "huggingface",
    "nvidia",
    "apple",
    "tesla",
    "twitter",
    "x",
    "github",
    "linkedin",
    "facebook ai research",
    "google deepmind",
    "deepmind"
}


KNOWN_PRODUCTS = {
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
    "pytorch"
}


KNOWN_PEOPLE = {
    "harrison chase",
    "sam altman",
    "elon musk",
    "mark zuckerberg",
    "sundar pichai",
    "satya nadella",
    "ilya sutskever",
    "andrew ng",
    "yann lecun",
    "geoffrey hinton",
    "demis hassabis"
}


RELATION_ALIASES = {
    "created": "CREATED",
    "create": "CREATED",
    "founded": "FOUNDED",
    "founder": "FOUNDED",
    "developed": "DEVELOPED",
    "built": "DEVELOPED",
    "integrated into": "INTEGRATED_INTO",
    "integrates with": "INTEGRATED_INTO",
    "integrated with": "INTEGRATED_INTO",
    "uses": "INTEGRATED_INTO",
    "used with": "INTEGRATED_INTO",
    "hired": "HIRED",
    "joined": "HIRED",
    "authored": "AUTHORED",
    "wrote": "AUTHORED"
}


# ============================================================
# HELPERS
# ============================================================

def normalize_name(name: str) -> str:

    name = re.sub(
        r"\s+",
        " ",
        name.strip()
    )

    return name


def canonical_key(name: str) -> str:

    return normalize_name(
        name
    ).lower()


def entity_type(name: str) -> str:

    key = canonical_key(
        name
    )

    if key in KNOWN_PEOPLE:
        return "Person"

    if key in KNOWN_ORGANIZATIONS:
        return "Organization"

    if key in KNOWN_FRAMEWORKS:
        return "Framework"

    if key in KNOWN_PRODUCTS:
        return "Product"

    return "Organization"


def add_entity(
    entities: Dict[str, Dict[str, str]],
    name: str,
    etype: str
):

    name = normalize_name(
        name
    )

    if not name:
        return

    key = canonical_key(
        name
    )

    if key not in entities:

        entities[key] = {
            "name": name,
            "type": etype
        }


def find_known_entities(
    text: str,
    entities: Dict[str, Dict[str, str]]
):

    lowered = text.lower()

    all_known = []

    for name in KNOWN_PEOPLE:
        all_known.append(
            (
                name,
                "Person"
            )
        )

    for name in KNOWN_ORGANIZATIONS:
        all_known.append(
            (
                name,
                "Organization"
            )
        )

    for name in KNOWN_FRAMEWORKS:
        all_known.append(
            (
                name,
                "Framework"
            )
        )

    for name in KNOWN_PRODUCTS:
        all_known.append(
            (
                name,
                "Product"
            )
        )

    # Longer names first
    all_known.sort(
        key=lambda x: -len(x[0])
    )

    for name, etype in all_known:

        if name.lower() in lowered:

            # Recover actual casing from known list
            add_entity(
                entities,
                name,
                etype
            )


def extract_capitalized_names(
    text: str,
    entities: Dict[str, Dict[str, str]]
):

    # Person-style names:
    # Harrison Chase
    person_pattern = re.compile(
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"
    )

    for match in person_pattern.finditer(
        text
    ):

        name = match.group(
            0
        )

        key = canonical_key(
            name
        )

        # Skip obvious sentence fragments
        if key in {
            "The Framework",
            "This Framework",
            "The Company",
            "The Organization"
        }:
            continue

        # If known person, Person
        if key in KNOWN_PEOPLE:

            add_entity(
                entities,
                name,
                "Person"
            )


# ============================================================
# RELATIONSHIP EXTRACTION
# ============================================================

def extract_relationships(
    text: str,
    entities: Dict[str, Dict[str, str]]
):

    relationships = []

    text_lower = text.lower()


    def add_relation(
        source: str,
        target: str,
        relation: str
    ):

        if not source or not target:
            return

        relationships.append(
            {
                "source": source,
                "target": target,
                "relation": relation
            }
        )


    # --------------------------------------------------------
    # Known entity lookup helper
    # --------------------------------------------------------

    def get_entity_name(
        phrase: str
    ):

        key = canonical_key(
            phrase
        )

        if key in entities:

            return entities[key][
                "name"
            ]

        return normalize_name(
            phrase
        )


    # --------------------------------------------------------
    # CREATED / FOUNDED
    #
    # Harrison Chase created LangChain
    # LangChain was created by Harrison Chase
    # OpenAI was founded by Sam Altman
    # --------------------------------------------------------

    for person_key in KNOWN_PEOPLE:

        person_name = (
            entities.get(
                person_key,
                {}
            ).get(
                "name"
            )
        )

        if not person_name:
            continue


        for target_key in (
            set(KNOWN_FRAMEWORKS)
            | set(KNOWN_ORGANIZATIONS)
            | set(KNOWN_PRODUCTS)
        ):

            if target_key not in entities:
                continue

            target_name = entities[
                target_key
            ]["name"]


            # Person created/founded/developed X
            pattern = (
                r"\b"
                + re.escape(
                    person_name
                )
                + r"\b"
                r".{0,80}\b"
                r"(created|founded|developed|built)\b"
                r".{0,50}\b"
                + re.escape(
                    target_name
                )
            )

            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):

                relation = (
                    "FOUNDED"
                    if re.search(
                        r"\bfounded\b",
                        re.search(
                            pattern,
                            text,
                            re.IGNORECASE
                        ).group(0),
                        re.IGNORECASE
                    )
                    else "CREATED"
                )

                add_relation(
                    person_name,
                    target_name,
                    relation
                )


            # X was created/founded/developed by Person
            pattern_reverse = (
                r"\b"
                + re.escape(
                    target_name
                )
                + r"\b"
                r".{0,50}\b"
                r"(created|founded|developed|built)\b"
                r".{0,50}\b"
                r"by\b"
                r".{0,30}\b"
                + re.escape(
                    person_name
                )
            )

            if re.search(
                pattern_reverse,
                text,
                re.IGNORECASE
            ):

                relation = (
                    "FOUNDED"
                    if "founded"
                    in re.search(
                        pattern_reverse,
                        text,
                        re.IGNORECASE
                    ).group(0).lower()
                    else "CREATED"
                )

                add_relation(
                    person_name,
                    target_name,
                    relation
                )


    # --------------------------------------------------------
    # INTEGRATED_INTO
    #
    # LangChain integrates with OpenAI
    # LangChain was integrated into OpenAI
    # --------------------------------------------------------

    for source_key in list(
        entities.keys()
    ):

        source_name = entities[
            source_key
        ]["name"]


        for target_key in list(
            entities.keys()
        ):

            if source_key == target_key:
                continue

            target_name = entities[
                target_key
            ]["name"]


            pattern = (
                r"\b"
                + re.escape(
                    source_name
                )
                + r"\b"
                r".{0,80}\b"
                r"(integrates with|integrated with|integrated into|uses|used with)\b"
                r".{0,50}\b"
                + re.escape(
                    target_name
                )
            )


            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    source_name,
                    target_name,
                    "INTEGRATED_INTO"
                )


    # --------------------------------------------------------
    # HIRED
    #
    # OpenAI hired Harrison Chase
    # Harrison Chase was hired by OpenAI
    # --------------------------------------------------------

    for org_key in KNOWN_ORGANIZATIONS:

        if org_key not in entities:
            continue

        org_name = entities[
            org_key
        ]["name"]


        for person_key in KNOWN_PEOPLE:

            if person_key not in entities:
                continue

            person_name = entities[
                person_key
            ]["name"]


            pattern = (
                r"\b"
                + re.escape(
                    org_name
                )
                + r"\b"
                r".{0,50}\bhired\b"
                r".{0,50}\b"
                + re.escape(
                    person_name
                )
            )


            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    org_name,
                    person_name,
                    "HIRED"
                )


            reverse_pattern = (
                r"\b"
                + re.escape(
                    person_name
                )
                + r"\b"
                r".{0,50}\bhired\b"
                r".{0,50}\bby\b"
                r".{0,50}\b"
                + re.escape(
                    org_name
                )
            )


            if re.search(
                reverse_pattern,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    org_name,
                    person_name,
                    "HIRED"
                )


    # --------------------------------------------------------
    # AUTHORED
    #
    # Harrison Chase authored X
    # X was authored by Harrison Chase
    # --------------------------------------------------------

    for person_key in KNOWN_PEOPLE:

        if person_key not in entities:
            continue

        person_name = entities[
            person_key
        ]["name"]


        for product_key in (
            set(KNOWN_PRODUCTS)
            | set(KNOWN_FRAMEWORKS)
        ):

            if product_key not in entities:
                continue

            product_name = entities[
                product_key
            ]["name"]


            pattern = (
                r"\b"
                + re.escape(
                    person_name
                )
                + r"\b"
                r".{0,50}\b"
                r"(authored|wrote)\b"
                r".{0,50}\b"
                + re.escape(
                    product_name
                )
            )


            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):

                add_relation(
                    person_name,
                    product_name,
                    "AUTHORED"
                )


    # --------------------------------------------------------
    # Deduplicate
    # --------------------------------------------------------

    unique = []
    seen = set()

    for relation in relationships:

        key = (
            relation["source"].lower(),
            relation["target"].lower(),
            relation["relation"]
        )

        if key not in seen:

            seen.add(
                key
            )

            unique.append(
                relation
            )

    return unique


# ============================================================
# EXTRACT GRAPH
# ============================================================

@app.post(
    "/extract-graph",
    response_model=ExtractResponse
)
def extract_graph(
    request: ExtractRequest
):

    if not request.text.strip():

        return ExtractResponse(
            entities=[],
            relationships=[]
        )


    entities = {}

    find_known_entities(
        request.text,
        entities
    )

    extract_capitalized_names(
        request.text,
        entities
    )


    relationships = extract_relationships(
        request.text,
        entities
    )


    return ExtractResponse(
        entities=list(
            entities.values()
        ),
        relationships=relationships
    )


# ============================================================
# GRAPH UTILITIES
# ============================================================

def normalize_graph(
    graph: Dict[str, Any]
):

    entities = graph.get(
        "entities",
        []
    )

    relationships = graph.get(
        "relationships",
        []
    )

    entity_names = {}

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

            entity_names[
                canonical_key(name)
            ] = name


    normalized_relationships = []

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


        if (
            source
            and target
        ):

            normalized_relationships.append(
                {
                    "source": source,
                    "target": target,
                    "relation": rel
                }
            )


            # Include unknown entities appearing
            # only in relationships
            entity_names.setdefault(
                canonical_key(
                    source
                ),
                source
            )

            entity_names.setdefault(
                canonical_key(
                    target
                ),
                target
            )


    return (
        entity_names,
        normalized_relationships
    )


# ============================================================
# QUESTION PARSING
# ============================================================

def infer_question_pattern(
    question: str
):

    q = question.lower()


    if (
        "who created"
        in q
        or "who founded"
        in q
        or "who developed"
        in q
    ):

        return "PERSON_BACKWARD"


    if (
        "who integrated"
        in q
        or "what integrates"
        in q
    ):

        return "INTEGRATION"


    if (
        "who was hired"
        in q
        or "who did" in q
        and "hire" in q
    ):

        return "HIRED"


    if (
        "who authored"
        in q
        or "who wrote"
        in q
    ):

        return "AUTHORED"


    if (
        "what organization"
        in q
        or "which organization"
        in q
    ):

        return "ORGANIZATION"


    if (
        "what framework"
        in q
        or "which framework"
        in q
    ):

        return "FRAMEWORK"


    return "GENERAL"


# ============================================================
# GRAPH SEARCH
# ============================================================

def bfs_paths(
    start_names: List[str],
    relationships: List[Dict[str, Any]],
    max_hops: int = 6
):

    adjacency = {}


    for relation in relationships:

        source = relation[
            "source"
        ]

        target = relation[
            "target"
        ]

        rel = relation[
            "relation"
        ]


        adjacency.setdefault(
            canonical_key(
                source
            ),
            []
        ).append(
            (
                target,
                rel
            )
        )


        # Reverse traversal is essential
        # for questions such as:
        #
        # "Who created LangChain?"
        #
        # when graph edge is:
        #
        # Harrison Chase -> LangChain
        #
        # CREATED
        #
        adjacency.setdefault(
            canonical_key(
                target
            ),
            []
        ).append(
            (
                source,
                rel
            )
        )


    results = []


    queue = []


    for start in start_names:

        queue.append(
            (
                start,
                [start],
                0
            )
        )


    visited = set()


    while queue:

        current, path, hops = queue.pop(
            0
        )


        state = (
            canonical_key(
                current
            ),
            hops
        )


        if state in visited:
            continue

        visited.add(
            state
        )


        if hops >= max_hops:
            continue


        for neighbor, relation in adjacency.get(
            canonical_key(
                current
            ),
            []
        ):

            new_path = (
                path
                + [neighbor]
            )


            results.append(
                {
                    "path": new_path,
                    "relation": relation,
                    "hops": hops + 1
                }
            )


            queue.append(
                (
                    neighbor,
                    new_path,
                    hops + 1
                )
            )


    return results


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


    if not question:

        return GraphQueryResponse(
            answer="I don't know",
            reasoning_path=[],
            hops=0
        )


    entity_names, relationships = normalize_graph(
        request.graph
    )


    if not relationships:

        return GraphQueryResponse(
            answer="I don't know",
            reasoning_path=[],
            hops=0
        )


    # --------------------------------------------------------
    # Identify entities mentioned in question
    # --------------------------------------------------------

    mentioned = []

    question_lower = question.lower()


    for key, name in entity_names.items():

        if key in question_lower:

            mentioned.append(
                name
            )


    # Longer names first
    mentioned.sort(
        key=lambda x: -len(x)
    )


    # --------------------------------------------------------
    # Search from mentioned entities
    # --------------------------------------------------------

    paths = bfs_paths(
        mentioned,
        relationships,
        max_hops=6
    )


    pattern = infer_question_pattern(
        question
    )


    # --------------------------------------------------------
    # Score possible answer paths
    # --------------------------------------------------------

    candidates = []


    for result in paths:

        path = result[
            "path"
        ]

        hops = result[
            "hops"
        ]

        relation = result[
            "relation"
        ]


        answer = path[-1]


        # Skip returning an entity already
        # explicitly named in question
        if canonical_key(
            answer
        ) in {
            canonical_key(x)
            for x in mentioned
        }:

            continue


        score = 0


        # ----------------------------------------------------
        # Pattern-based scoring
        # ----------------------------------------------------

        if pattern == "PERSON_BACKWARD":

            if relation in {
                "CREATED",
                "FOUNDED",
                "DEVELOPED"
            }:

                score += 10


        elif pattern == "INTEGRATION":

            if relation == "INTEGRATED_INTO":

                score += 10


        elif pattern == "HIRED":

            if relation == "HIRED":

                score += 10


        elif pattern == "AUTHORED":

            if relation == "AUTHORED":

                score += 10


        # Prefer shorter paths
        score -= hops


        candidates.append(
            (
                score,
                hops,
                answer,
                path
            )
        )


    # --------------------------------------------------------
    # No answer
    # --------------------------------------------------------

    if not candidates:

        return GraphQueryResponse(
            answer="I don't know",
            reasoning_path=[],
            hops=0
        )


    # --------------------------------------------------------
    # Deterministic ordering
    # --------------------------------------------------------

    candidates.sort(
        key=lambda x: (
            -x[0],
            x[1],
            x[2].lower()
        )
    )


    best = candidates[0]


    return GraphQueryResponse(
        answer=best[2],
        reasoning_path=best[3],
        hops=best[1]
    )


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


    if not request.entities:

        return CommunitySummaryResponse(
            community_id=community_id,
            summary=(
                "This community contains no entities "
                "or relationships."
            )
        )


    entity_names = request.entities


    # --------------------------------------------------------
    # Build relation descriptions
    # --------------------------------------------------------

    descriptions = []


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


        relation_text = {
            "CREATED": "created",
            "FOUNDED": "founded",
            "DEVELOPED": "developed",
            "INTEGRATED_INTO": "integrates with",
            "HIRED": "hired",
            "AUTHORED": "authored"
        }.get(
            rel,
            rel.lower()
        )


        descriptions.append(
            (
                source,
                relation_text,
                target
            )
        )


    # --------------------------------------------------------
    # Generate deterministic summary
    # --------------------------------------------------------

    if descriptions:

        first = descriptions[0]


        summary = (
            f"This community centers around "
            f"{first[0]}, which "
            f"{first[1]} "
            f"{first[2]}."
        )


        # Add additional relationships
        for source, relation, target in descriptions[1:]:

            summary += (
                f" {source} "
                f"{relation} "
                f"{target}."
            )


    else:

        if len(
            entity_names
        ) == 1:

            summary = (
                f"This community centers around "
                f"{entity_names[0]}."
            )

        else:

            summary = (
                "This community includes "
                + ", ".join(
                    entity_names
                )
                + "."
            )


    return CommunitySummaryResponse(
        community_id=community_id,
        summary=summary
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def health():

    return {
        "status": "ok",
        "service": "GraphRAG Pipeline API",
        "endpoints": [
            "/extract-graph",
            "/graph-query",
            "/community-summary"
        ]
    }