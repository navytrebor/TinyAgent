import json
import urllib.request

#Prompt
messages = [{"role":"user","content":"What is 5.1 times 7.3?"}]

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

#Prepare the data
body = {
    "model": "gemma4:e4b",
    "messages": messages,
    "stream": False,
    "tools": [tool_schema],
}

#Prepare the request
request = urllib.request.Request("http://localhost:11434/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}
                                 )

#Call and parse the response
with urllib.request.urlopen(request) as response:
    data = json.loads(response.read())
    print(data["choices"][0]["message"])

