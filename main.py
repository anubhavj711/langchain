from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-code!")
    information = """
    Sir Alexander Fleming (6 August 1881 – 11 March 1955)[2] was a Scottish physician and microbiologist. He shared the 1945 Nobel Prize in Physiology or Medicine with Howard Florey and Ernst Chain "for the discovery of penicillin and its curative effect in various infectious diseases".[3] This was the first antibiotic substance discovered. His discovery in 1928 of what was later named benzylpenicillin (or penicillin G) from the mould Penicillium rubens has been described as the "single greatest victory ever achieved over disease".[4][5][6][7][8]

He also discovered the enzyme lysozyme from his nasal discharge in 1922, and along with it a bacterium he named Micrococcus lysodeikticus, later renamed Micrococcus luteus.

Fleming was knighted for his scientific achievements in 1944.[9] In 1999, he was named in Time magazine's list of the 100 Most Important People of the 20th century. In 2002, he was included in the BBC's television poll of the 100 Greatest Britons, and in 2009, he was also voted third "greatest Scot" in an opinion poll conducted by STV, behind only Robert Burns and William Wallace.
    """

    summary_template = """
    given the information {information} about a person, I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    #llm = ChatGroq(model="allam-2-7b", temperature=0)
    llm = ChatOllama(model="gemma3:270m", temperature=0)

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
