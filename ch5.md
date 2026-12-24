# Tool usage, Learning, and Protocols
Tools, in the form of functions and APIs, allow LLMs to step into the real world and interact with any system exposed to the LLM.
Without tools, agents can only *think and plan* but not *act* autonomously.
The degree of autonomy also decides how tools are used. If there is no autonomy, but there is a fixed flow, then tools can be used in a predefined order. In contrast, systems with larger autonomy allow agents to choose which tools to use and when. 

## Tool Usage

### Tool creation

Although tools come in various forms, they are typically functions that can be accessed through either an API or some internal code. 
Creating tools can be straightforward, but the LLM should be taken into account when designing them.

### Tool Definition

After creating the tool, we need to inform the LLM what the tool does. There are several methods by which we can communicate this to the LLM:
- Learning: (Specific) tool definition and usage are learned during training
- Prompting: the tool definition is shared with the LLM through structured prompts

#### Using natural language

As (reasoning) LLMs are becoming easier to steer and dynamically learn to use tools, we can share the tool definitions through prompts. When you have a small set of tools the LLM should use, you can share that through the system prompt:
```python
system_prompt = """
...
#Tool Definition
You can use the following tools:
-multiply(a,b): multiply two numbers
-divide(a,b): divides y by b

#Tool Usage
When you need to use them write:[function_name(value1,value2)]
"""
```
The only thing you need then is a small piece of code that recognizes when a tool is being called. This is called a **validator** or **parser** and requires the LLM to closely follow the usage instructions.
It can therefore be quite error-prone because small errors in following the instructions might result in incomplete calls to the tools.
If we re-register the tool with the prompt:
```python
tools = Tools()
tools.add_tool(
    name="multiply",
    func="multiply",
    description="Multiplies two numbers: multiply(a:str,b:str)"
)
#Show prompt
print(tools.prompt)
```
which gives us:
```python
#Tools
        
        if needed you can only use the following tools to assist you
        in completing tasks:
        multiply:Multiplies two numbers: multiply(a:str,b:str)
        
        To use a tool, respond with JSON:
        {"  tool:"name","kwargs":{"param":"value"}}
```
This is the system prompt that the model will always have access to.

#### Using structured function calling

We can define each tool in structured schemas. These are typically JSON schema objects that include function's name, description, and its parameters(types, required fields, ranges, etc.).
```python
tool_schema = {
    "type":"function",
    "function":{
        "name":"multiply",
        "description":"Multiply two numbers",
        "parameters":{
            "type":"object",
            "properties":{
                "a":{
                    "type":"number",
                    "description":"First number"
                },
                "b":{
                    "type":"number",
                    "description":"Second number"
                }
            },
            "required":[
                "a",
                "b"
            ]
        }
    }
}
```
These schemas are often passed as a separate parameter when using external APIs. OpenAI, for instance, uses the tools parameter where you can send other the JSON schema of your tools (https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses). This allows the LLM or even the agent to treat it as special metadata and process it beforehand if necessary.
Although we are using structured JSON schemas for communication, the LLM still has to interpret how to use the tools and when, which makes tool usage a difficult task. Therefore, the most descriptive and clear the schema, the more likely the LLM will make the right tool call decision.
![Diagram showing the JSON format an LLM uses for tool calls, with the tool name and its arguments represented as structured fields. The wider context is a technical explanation of structured function calling; no emotional tone is conveyed.](JSON-formatforLLM.png)


Best practices for defining functions to take into account:
- Document your tool: extensive descriptions to allow your agent to have a better understanding of what the tool is capable of.
- Minimize the number of tools.
- Minimize the scope of a tool.

### Tool Selection

In tool selection, that is where reasoning LLMs shine. As with context engineering, the process of discovering tools might be helped with methodologies like RAG, where you store all tool in schemas in a separate database for the LLM to discover. 

### Tool calling

When the LLM ends its thinking process, it can start creating the tool call. It will output a string, and if the LLM is capable enough, correctly format the tool call with the given arguments. 

We have to extend the Tools class further with functions that extract and parse the JSON call.
**Note:**
Although regular expressions can be used to extract our tool, they will not work if the tool call has a very slightly different structure or if the JSON structure is more complex. Instead more robust techniques might be needed, such as:
- **jsonschema**, a Python package for validating JSON schemas
- **Pydantic**, a Python package for data validation. It can be used to create data classes where each piece of data can be validated. It allows you to create JSON schemas of your tools to feed the LLM. Likewise the output of the LLM can be converted to JSON and validated through Pydantic.

### Tool Output processing

To feed the output back in the LLM, we can use the messages structure with 2 roles:

- assistant: The assistant calls the tool
- tool: the output of the tool is returned

By updating the messages to include this additional information, we are essentially informing the LLM that these steps were taken. Calling the tool was done outside of the LLM's view, and it therefore has no knowledge of what actually happened. As such, we pretend as if the LLM executed the tool, while that was done by the user or an automated system. 
![JSON structure used to call tool diagram](ExampleToolCall.png)

The specific tool role is used only by LLMs that were trained specifically to perform native tool calling. For LLMs that were not trained with specific tool-calling tokens, the approach is a bit different.
Instead of using the tool role, we can use the user role and act as if we are explicitly telling the LLM what the output of the call was. This is done in the Tools class by adding the functions:
- observation: returns the output of the tool call
- is_done: stops the TinyAgent if there is no tool call or it calls the final_answer tool (chapter 6).
![Tool Call Output Diagram](ToolCallOutput.png)
Of note is the observation function, which returns the role (user) and the output of the tool call as an OBSERVATION tag. This OBSERVATION tells the model that the user has observed the tool call and gives back the result. 

#### The system prompt
In the `__init__`of the TinyAgent, we now add a system prompt. This serves as a nice way for the agent to keep track of what tool it has available. With `self.tools.prompt`, we add the tools' definitions to the system prompt. 

**Note:**
The SummarizationMemory would actually not work well with Tools since it continuously overrides the system prompt to track the summarized conversation history. Tools requires keeping the tool definition in the system prompt; this would essentially remove any information the LMM has about tools.
A solution would be to always update a section of the system prompt rather than replacing it entirely. 

#### A single step
a single step (`_step`) consists of the following components:
- Generate a response: The LLM generates a response with `self.llm.generate`. You can call this the THOUGHT of the LLM, as it contains what it thinks about the current situation and how it would like to act.
- Tool parsing: If there is a tool call, it is parsed with `self.tools.parse`. This converts the string to a structure JSON output.
- Tool execution: if there is a parsed tool call, it is executed with `_execute_action`
- Stopping mechanism: If there is no tool call, we stop execution entirely. 

#### Executing an action
Executing an action (_execute_action) consists of 2 steps:
- Execute tool call: Executing the JSON tool call with `self.tools.execute(response)`, which performs the tool call.
- track the result: Track the output of the tool call. The LLM has to know what the output is in order to decide what to do next. We do this by adding the output as the user role and describing it with the prefix OBSERVATION.

Finally, we track the state of the agent with the Trajectory module and conversation history with the Memory module.

**Note:** 
The capitalized words: THOUGHT, OBSERVATION, ACTION, and ANSWER are steps relating to the Reason and Act (ReAct) framework that we will use to create autonomous behavior. These mean the following:
- THOUGHT: The reasoning of the LLM on what to do next
- ACTION: The action or tool calls of the LLM are structured as JSON.
- OBSERVATION: The output of the ACTION the LLM took.
- ANSWER: The LLM's final answer after runnig for one or more steps.

#### Running the TinyAgent with tool-calling capabilities

```python
from llm import LLM
from tools import Tools
llm = LLM(model="gemma3:12b")
tools = Tools()
from toolbox import multiply
tools.add_tool(name="multiply",func=multiply,description="Multiplies two numbers:multiply(a:str,b:str)")
from memory import Memory
memory = Memory()
from agent import TinyAgent
agent = TinyAgent(llm=llm,memory=memory,tools=tools)
agent.run("What is 5.1 times 7.3?")

'OBSERVATION:37.23'

print(agent.memory.get_messages())

[{'role': 'system', 'content': 'You are a helpful assistant.\n\n\n        #Tools\n        \n        if needed you can only use the following tools to assist you\n        in completing tasks:\n        multiply:Multiplies two numbers:multiply(a:str,b:str)\n        \n        To use a tool, respond with JSON:\n        {"tool:"name","kwargs":{"param":"value"}}\n        '}, {'role': 'user', 'content': 'What is 5.1 times 7.3?'}, {'role': 'assistant', 'content': '{"tool":"multiply","kwargs":{"a":"5.1","b":"7.3"}}'}, {'role': 'user', 'content': 'OBSERVATION:37.23'}]

```
## Tool Learning

### In-Context learning

In-Context learning, the ability of LLMs to learn from a few examples in their context, is an exceptionally useful technique to enable new behavior in LLMs without the need to fine-tune them. It is also known as **few-shot prompting** or **few-shot learning**, where you provide several examples to the LLM to learn from. 
Specifically, it's a prompt engineering technique where you give some examples of the behavior that you want the LLM to repeat.
![In-Context learning Diagram](InContextlearning.png)  
Since LLMs are great at pattern recognition, providing these example tool calls helps them follow the structure of the tool call we had in mind.

### Supervised Fine-tuning (SFT)

A great alternative to in context learning is to train the model using supervised fine tuning (SFT) to distill knowledge and capabilities on tool calling into the model itself. 
An interesting technique to explore SFT for tool calling is **Toolformer**, a model trained to decide which APIs to call and how.
Toolformer embeds the call and its output in the text it is generating. It does so by using the [ and ] tokens to indicate the start and end of calling a tool. 
When given a prompt "What is 5.1 times 7.3?", it starts generating tokens until it reaches the [ token:
![Toolformer produces the first start tool token diagram](ToolFormer[.png)
The [ token tells the LLM that it should start selecting the tool and generate the appropriate parameters following a fixed format. It does it until it reaches the -> token.
![Toolformer generates tool selection and argument diagram](ToolFormer->.png)
The -> token tells the LLM that it can now completely stop generating tokens if a user of an automated system executes the selected tool. The output of the tool is added to the previously generated tokens, along with the ] token.
![Tool is excuted and the output is returned diagram](ToolFormer].png)
The token ] tells the LLM that the tool has been executed and the tool call, along with the output, is now part of the previously generated tokens. 
The input/output of this process is therefore as follows:
- Input: "What is 5.1 times 7.3?"
- Output: "5.1*7.3 is[Calculator(5.1*7.3)->37.23]The answer is 37.23"

### Reinforcement Learning (RL)

In the context of RL for tool usage, tool-learning is often integrated into the thinking process of modeld that support advanced reasoning. This is called **Tool-Integrated Reasoning (TIR)**, which involves incorporating tools into the resoning traces of an LLM.

#### ToolIRL

This framework differentiates between stages of thinking, tool calling and answering the query, the developers used the `<thinking></thinking>`,`<tool_call></tool_call>`, and `<answer></answer>` tokens, respectively.
Two rewards are defined to enable tool usage:
- Correctness: Is a tool called correctly?
- Format: Is the appropriate format used?

#### Search-R1

In this framework, the LLM learns to generate one or more search queries during step-by-step reasoning autonomously. The framework starts with specifying how the model should interleave reasoning with the search engine. The prompt template is tructured into three parts. First, the reasoning traces are created with `<think></think>`tokens, then the search engine calling function with`<search></search>`where the output is reintgrated with `<information></information>`, and finally, the answer through `<answer></answer>`tokens.

#### TinyAgent with native tool-calling capabilities

Most inference engines make use of a standardized format in describing tools, namely JSON. We can use JSON to describe a tool and pass it to the LLM for it to use. 
Refer to `toolcall.py`.
Ollama handles various things, but two stand out. First, it communicates to the LLM which tools exist. Second it converts the LLM tool call to this parsed output. 
The Gemma 4 E4B's chat template uses several special tokens to parse the input and output of the model.
![Gemma4:E4B Chat template diagram](Gemma4e4bChattemplate.png)
To define a given tool, such as the multiply function we covered, it expects the format as shown below:
![Gemma4:E4B tool declaration diagram](Gemma4e4bToolDeclaration.png)
Under the hood, inference engines convert the JSON schema we used in tool_schema to whatever LLM expects. 

We now explore how we can use the native tool-calling capabilities of an LLM and use them in our TinyAgent. The following needs to be implemented:
- Creating a tool_to_schema function: to convert a Python function to an OpenAI-compatible JSON format.
- Creating the NativeTool class: A variant of Tools that creates and parses tool calls.

The NativeTools class follows Tools closely and makes a couple of changes:
- schemas: Create an OpenAI-compatible schema in JSON.
- prompt: No prompt is needed because it is handled by the inference engine.
- parse: Converts the LLM's tool call into JSON and stores it in the Response class.
- observation: The observation is now tracked in the tool role.

```python
from tools import NativeTools
tools = NativeTools()
from llm import LLM
llm = LLM(model="gemma4:e4b")
from memory import Memory
memory = Memory()
from toolbox import multiply
tools.add_tool("multiply",multiply)
from agent import TinyAgent
agent = TinyAgent(llm=llm,memory=memory,tools=tools)
agent.run("What is 5.1 times 7.3?")
```
Let's look at the memory to see if and how it called the tool
```python
print(agent.memory.get_messages())
````
Gives:
```
[{'role': 'system', 'content': 'You are a helpful assistant.\n\n'}, {'role': 'user', 'content': 'What is 5.1 times 7.3?'}, {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'call_o4b621r5', 'index': 0, 'type': 'function', 'function': {'name': 'multiply', 'arguments': '{"a":"5.1","b":"7.3"}'}}]}, {'role': 'tool', 'content': '37.23'}]
````
The agent uses tool_call to identify the tool and parameters while the tool role is used to observe the output.

## Model Context Protocol

**Model Context Protocol** standardizes how you would connect tools and APIs with different structures to your LLM. MCP is an open standard and framework developed by Anthropic and released in November 2024. As a protocol, it facilitates two-way communication between tools and LLMs. 
### Core Components
MCP consists of three components:
- MCP host: LLM application that manages connections, interprets tool schema, and manages routing.
- MCP client: Maintains one-to-one connections with MCP servers.
- MCP server: Provides context, tools, and capabilities to the LLM.

The **MCP host** is any application that uses an LLM to use external tools. Typical examples are chat assistants like ChatGPT or Claude and IDE extensions like Cursor or GitHub Copilot. This is the "brain" of the MCP flow and it makes calls to the MCP servers via the MCP client.

The **MCP client** maintains connections with the MCP servers. They exist within the host and handle connection management, discovery of tool capabilities, request forwarding, etc. Compared to the host, a client is a piece of code that handles the communication with the MCP servers, whereas the MCP host only initiates the communication.

The **MCP server** is a lightweight program that exposes APIs and tools via the MCP standard. These servers often connect to a specific data source or service. For instance, an MCP server might connect to all API endpoints of arXiv to search, load and view academic papers.
Servers expose three kinds of primitives to clients: **tools** (actions the LLM can invoke), **resources (data the host can load as context, like files, documents, and datasets), and prompts (reusable templates). The MCP host (e.g. GitHub Copilot) contains one MCP client per server it connects to. 

![The three MCP components Diagram](MCPComponents.png)

### The MCP flow
