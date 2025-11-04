import time, os, requests
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field

ACTIVELOOP_TOKEN = os.environ.get("ACTIVELOOP_TOKEN")
BASE_URL="http://0.0.0.0:8080/api"

BEARER_TOKEN = f"BEARER {ACTIVELOOP_TOKEN}"
AUTHN_HEADERS = {
    "Authorization": BEARER_TOKEN,
}

class Search(BaseModel):
    text: str = ""
    embedding_tensor: Optional[str] = ""
    inv_text: str = ""
    inv_tensor: str = ""
    
    filters: Optional[Dict] = None
    top_k: int = 10
    continuation_token: Optional[str] = None


class SearchResponse(BaseModel):
    results: Any
    continuation_token: Optional[str] = None
    total_results: Optional[int] = None
    has_more: bool = False


def extract_body_from_error_if_exists(e: requests.exceptions.RequestException) -> dict:
    try:
        if hasattr(e, 'response') and e.response is not None:
            return e.response.json()
        return {"error": str(e)}
    except (requests.exceptions.JSONDecodeError, AttributeError):
        return {"error": str(e)}


def handle_request_error(operation: str, e: Exception, start_time: float = None) -> None:
    """Handle various types of request errors uniformly"""
    elapsed = f" after {time.time() - start_time:.2f} seconds" if start_time else ""
    
    if isinstance(e, requests.exceptions.ConnectionError):
        raise requests.exceptions.RequestException(
            f"Failed to connect while {operation}{elapsed}. The server may be down or unreachable: {str(e)}"
        )
    elif isinstance(e, requests.exceptions.Timeout):
        raise requests.exceptions.RequestException(
            f"Request timed out while {operation}{elapsed}: {str(e)}"
        )
    elif isinstance(e, requests.exceptions.RequestException):
        raise requests.exceptions.RequestException(
            f"Failed while {operation}{elapsed}: {str(e)}. "
            f"Response: {extract_body_from_error_if_exists(e)}"
        )
    else:
        raise e



def retrieve_docs(org_id: str, ds_name: str, query: Search) -> SearchResponse:
    """2. Retrieve/Query docs from dataset using TQL query

    Args:
        org_id: Organization ID
        ds_name: Dataset name
        query: Search object containing search parameters like text, filters, etc.
    Returns:
        Doc: Document object containing query results

    Raises:
        requests.exceptions.RequestException: If the API request fails
        requests.exceptions.JSONDecodeError: If the response cannot be parsed as JSON
    """
    start_time = time.time()
    try:
        response = requests.post(
            f"{BASE_URL}/vector-search/search/{org_id}/{ds_name}",
            json=query.model_dump(),
            headers=AUTHN_HEADERS,
            timeout=30  # Add timeout
        )
        response.raise_for_status()
        json_response = response.json()
        elapsed_time = time.time() - start_time
        print(f"Search completed in {elapsed_time:.2f} seconds {json_response}")

        if json_response is None:
            raise ValueError("Received null response from API")

        # Transform the API response into the expected Doc format

        return SearchResponse(**json_response)
    except Exception as e:
        handle_request_error("retrieving documents", e, start_time)


if __name__ == "__main__":

    org_id = "scripts"
    ds_name = "ds"

    search_data = Search(
        text="Gordon Ramsay",
        embedding_tensor = "title_emb",
        # inv_text="Youtube",
        # inv_tensor="title1",
        top_k=10,
        #1 bool case
        filters = {
            'something': {'value': True},
        }
        #2 generic case
        # filters={
        #     'unique_filed_id': {'value': ['tqST9EcunHg', 'NzUgvM3BBQs']},
        # }
        #json case
        # filters={
        #     "power_keywords": {
        #         "content": 'couple'
        #     }
        # }
    )


    docs = retrieve_docs(org_id, ds_name, search_data)
    while docs.continuation_token:
        search_data.continuation_token = docs.continuation_token
        docs = retrieve_docs(org_id, ds_name, search_data)