from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable


load_dotenv()

@traceable
def main():
    print("Hello from langchain-course!")
    print(os.environ.get("OPENAI_API_KEY"))

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. Two interesting facts about them
    """

    information = "The same year, Musk, who had made hundreds of millions of dollars in other business ventures, founded his third company, Space Exploration Technologies (SpaceX). He announced that its goal was to develop and manufacture space launch vehicles. SpaceX was awarded a $1.6 billion NASA contract in 2008 for twelve flights of the Falcon 9 rocket and Dragon spacecraft to the International Space Station (ISS), beginning in 2011 as a replacement for the Space Shuttle."
    information += "In September 2009, SpaceX’s Falcon 1 rocket became the first privately funded liquid-fuelled vehicle to put a satellite into Earth orbit. On 25 May 2012, the SpaceX Dragon vehicle docked with the ISS. This made SpaceX the first commercial company to launch and dock a vehicle to the International Space Station. Musk is currently working on delivering astronauts to the International Space Station. He is also planning on the human exploration and settlement of the planet Mars, with a permanent base on the Red Planet no later than the year 2031."
    summary_prompt_template = PromptTemplate(input_variables=["information"], template=summary_template)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = summary_prompt_template | llm  
    response = chain.invoke(input={"information": information})
    print(response.content) 

if __name__ == "__main__":
    main()

