from llm import LLM
from memory import Memory
from tools import Tools
from toolbox import multiply
from agent import TinyAgent

llm = LLM(model="gemma4:e4b")

memory = Memory()

tools = Tools()
tools.add_tool(name="multiply", func=multiply, description="Multiply two numbers. Arguments: a (number), b (number)")

agent = TinyAgent(llm, memory, tools)

response = agent.run('Hi my name is Yvan, I am the author of "etre Meinhold Werner"')

print(agent.memory.get_messages())

print(response)

from utils import TrajectoryViewer

viewer = TrajectoryViewer(agent.trajectory)

viewer