
import logging
from unittest.mock import Mock

from groq import RateLimitError, InternalServerError
from retry_handler import call_groq_with_retry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def create_success_response():
    return Mock(
        choices=[
            Mock(
                message=Mock(
                    content="Mock API response successful"
                )
            )
        ]
    )


def run_test(test_name, simulated_errors):
    print(f"\n{'=' * 50}")
    print(f"TEST: {test_name}")
    print("=" * 50)

    mock_client = Mock()

    mock_client.chat.completions.create.side_effect = (
        simulated_errors + [create_success_response()]
    )

    response = call_groq_with_retry(
        mock_client,
        "test-model",
        [{"role": "user", "content": "Test request"}]
    )

    print("\nFinal response:", response.choices[0].message.content)
    print(
        "Total API attempts:",
        mock_client.chat.completions.create.call_count
    )


# Test 1: Simulate HTTP 429 errors
rate_limit_errors = [
    RateLimitError(
        "Rate limit exceeded",
        response=Mock(status_code=429, headers={}),
        body={"error": "rate_limit_exceeded"}
    ),
    RateLimitError(
        "Rate limit exceeded",
        response=Mock(status_code=429, headers={}),
        body={"error": "rate_limit_exceeded"}
    )
]

# Test 2: Simulate HTTP 500 errors
server_errors = [
    InternalServerError(
        "Internal server error",
        response=Mock(status_code=500, headers={}),
        body={"error": "server_error"}
    ),
    InternalServerError(
        "Internal server error",
        response=Mock(status_code=500, headers={}),
        body={"error": "server_error"}
    )
]


if __name__ == "__main__":
    run_test("HTTP 429 Rate Limit", rate_limit_errors)
    run_test("HTTP 500 Server Error", server_errors)

    print("\nAll retry demonstrations completed.")
