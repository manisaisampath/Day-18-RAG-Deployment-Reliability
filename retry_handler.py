
import logging

from groq import RateLimitError, InternalServerError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception,
    before_sleep_log,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def should_retry(exception):
    return isinstance(
        exception,
        (RateLimitError, InternalServerError)
    )


@retry(
    retry=retry_if_exception(should_retry),
    wait=wait_exponential_jitter(
        initial=1,
        max=10,
        jitter=1
    ),
    stop=stop_after_attempt(4),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True
)
def call_groq_with_retry(groq_client, model, messages):
    return groq_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        timeout=20
    )