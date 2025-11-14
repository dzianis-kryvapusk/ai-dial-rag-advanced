import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


class DialEmbeddingsClient:
    def __init__(self, deployment_name: str, api_key: str):
        if not api_key or api_key.strip() == "":
            raise ValueError("API key is not provided")
        self._api_key = api_key

        self._endpoint = DIAL_EMBEDDINGS.format(model=deployment_name)

    def get_embeddings(self,
                       inputs: str | list[str],
                       dimensions: int) -> dict[int, list[float]]:
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json"
        }
        request_data = {
            "input": inputs,
            "dimensions": dimensions,
        }

        response = requests.post(url=self._endpoint, headers=headers, json=request_data, timeout=10)

        if response.status_code == 200:
            response_json = response.json()
            data = response_json.get("data", [])
            return {embd['index']: embd['embedding'] for embd in data}
        raise Exception(f"HTTP {response.status_code}: {response.text}")
