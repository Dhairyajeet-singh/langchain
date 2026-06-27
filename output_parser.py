import sys
from enum import Enum
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    CommaSeparatedListOutputParser,
    PydanticOutputParser,
    XMLOutputParser,
)
from langchain_classic.output_parsers import (
    StructuredOutputParser,
    ResponseSchema,
    DatetimeOutputParser,
    EnumOutputParser,
    OutputFixingParser,
    RetryOutputParser,
)

from pydantic import BaseModel, Field

load_dotenv()
MODEL = "openai:gpt-4o-mini"
model = init_chat_model(MODEL, temperature = 0.7)

def demo_str():
    "Simplest parser: pulls .content out of the aimessage as a str"
    parser = StrOutputParser()
    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in exactly one sentence"
    )

    chain = prompt | model | parser
    result = chain.invoke({"topic": "Vector Embeddings"})

    print(f"type: {type(result)}")
    print(f"result: {result}")

def demo_csv_list():
    parser = CommaSeparatedListOutputParser()
    prompt = ChatPromptTemplate.from_template(
        "List five {category}. \n {format_instruction}"

    ).partial(format_instruction = parser.get_format_instructions())
    chain = prompt | model | parser
    result = chain.invoke({"category": "Most useful AI research papers, which changed AI forever"})
    print("type:", type(result))
    print(result)

def demo_json():
    parser = JsonOutputParser()
    prompt = ChatPromptTemplate.from_template(
        "Give details about {city} as JSON with keys 'name', 'country', "
        "'population'.\n{format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | model | parser
 
    print(chain.invoke({"city": "Bengaluru"}))   # dict
 
    print("\n-- streaming partial dicts --")
    for partial in chain.stream({"city": "Tokyo"}):
        print(partial)

class Movie(BaseModel):
    title: str = Field(description="the movie's title")
    year: int = Field(description="Release year as int")
    genres: list[str] = Field(description="list of genres")
    rating: float = Field(description="IMDB rating (out of 10) as float")
def demo_pydantic():
    parser = PydanticOutputParser(pydantic_object=Movie)
    prompt = ChatPromptTemplate.from_template(
        "Return information about the movie '{title}'.\n {format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | model | parser
    result = chain.invoke({"title": "Avengers: Endgame"})
    print(f"type: {type(result)}")
    print("Just the year:", result.year)

def demo_structured():
    schemas = [
        ResponseSchema(name="answer", description="the answer to the question"),
        ResponseSchema(name="source", description="a URL or reference used"),
    ]
    parser = StructuredOutputParser.from_response_schemas(schemas)
    prompt = ChatPromptTemplate.from_template(
        "Answer the question.\n{format_instructions}\nQuestion: {question}"
    ).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | model | parser
    print(chain.invoke({"question": "What year did Apollo 11 land on the moon?"}))

def demo_datetime():
    parser = DatetimeOutputParser()
    prompt = ChatPromptTemplate.from_template(
        "When did '{event}' happen?\n{format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | model | parser
    result = chain.invoke({"event": "the fall of the Berlin Wall"})
    print("type:", type(result))          # <class 'datetime.datetime'>
    print(result)
 
 
class Sentiment(Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
 
 
def demo_enum():
    parser = EnumOutputParser(enum=Sentiment)
    prompt = ChatPromptTemplate.from_template(
        "Classify the sentiment of this review.\n{format_instructions}\nReview: {review}"
    ).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | model | parser
    result = chain.invoke({"review": "Worst service I've ever had."})
    print("type:", type(result))          # <enum 'Sentiment'>
    print(result, "->", result.value)

def demo_xml():
    parser = XMLOutputParser(tags=["recipe", "ingredient", "step"])
    prompt = ChatPromptTemplate.from_template(
        "Give a short recipe for {dish}.\n{format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | model | parser
    print(chain.invoke({"dish": "masala chai"}))  

def demo_output_fixing():
    base = PydanticOutputParser(pydantic_object=Movie)
    fixing = OutputFixingParser.from_llm(llm=model, parser=base)

    broken = "{'title': 'Interstellar', 'year': 2014, 'genres': ['sci-fi'], 'rating': 8.6,}"
    try:
        base.parse(broken)
    except Exception as e:
        print("base parser failed as expected:", type(e).__name__)
 
    fixed = fixing.parse(broken)
    print("fixed type:", type(fixed))
    print(fixed)

def demo_retry():
    base = PydanticOutputParser(pydantic_object=Movie)
    retry = RetryOutputParser.from_llm(llm=model, parser=base)
 
    prompt = PromptTemplate(
        template="Return info about '{title}'.\n{format_instructions}",
        input_variables=["title"],
        partial_variables={"format_instructions": base.get_format_instructions()},
    )
    prompt_value = prompt.format_prompt(title="The Matrix")
 
    # Bad completion missing required fields — retry re-runs WITH the prompt
    # value so the model has context to produce a complete object.
    bad_completion = '{"title": "The Matrix"}'
    result = retry.parse_with_prompt(bad_completion, prompt_value)
    print("type:", type(result))
    print(result)
 
 
def demo_with_structured_output():
    structured_model = model.with_structured_output(Movie)
    result = structured_model.invoke("Give me details about the movie 'The Matrix'.")
    print("type:", type(result))          # <class '__main__.Movie'>
    print(result)

DEMOS = {
    "str": demo_str,
    "csv": demo_csv_list,
    "json": demo_json,
    "pydantic": demo_pydantic,
    "structured": demo_structured,
    "datetime": demo_datetime,
    "enum": demo_enum,
    "xml": demo_xml,
    "fixing": demo_output_fixing,
    "retry": demo_retry,
    "structured_output": demo_with_structured_output,
}
 
 
def main():
    selected = sys.argv[1:] or DEMOS.keys()
    for name in selected:
        if name not in DEMOS:
            print(f"unknown demo '{name}'. options: {', '.join(DEMOS)}")
            continue
        print("\n" + "=" * 70)
        print(f"DEMO: {name}")
        print("=" * 70)
        try:
            DEMOS[name]()
        except Exception as e:
            print(f"[{name}] raised {type(e).__name__}: {e}")
 
 
if __name__ == "__main__":
    main()