# Runbook – RAG Assistant Deployment and Reliability

## Purpose

This runbook describes how to monitor, troubleshoot, recover and roll back the deployed FastAPI-based RAG assistant.

## System Overview

The application uses FastAPI, ChromaDB, Sentence Transformers and Groq LLM APIs. It is packaged using Docker and automated through GitHub Actions.

## Monitoring and Alerts

The following conditions should be monitored:

| Metric / Condition | Alert Condition | Recommended Action |
|---|---|---|
| API errors | Repeated HTTP 500 or 503 responses | Inspect application logs and dependencies |
| API latency | Requests exceed the configured 30-second timeout | Check model response time and retrieval performance |
| Rate limiting | Repeated HTTP 429 responses | Investigate request volume and rate-limit usage |
| LLM rate limits | Groq returns HTTP 429 | Allow retry handler to retry with exponential backoff |
| LLM server errors | Groq returns HTTP 500 | Check provider status and fallback execution |
| Model failure | Both primary and fallback models fail | Investigate model availability and API credentials |
| Service health | `/health` does not return healthy status | Restart and investigate the API service |
| CI failure | GitHub Actions workflow fails | Inspect the failed job and correct the issue |

These are monitoring conditions and recommended responses; automated alert notifications must be configured separately.

## Incident Response

**API service unavailable**

- Check whether the Docker container is running.
- Inspect container logs.
- Verify API configuration and environment variables.
- Restart the container after correcting the issue.
- Verify `/health` and `/docs`.

**LLM API failure**

- Check Groq API availability.
- Verify the primary model configuration.
- Check retry logs for HTTP 429 and 500 errors.
- Verify that the fallback model is configured and accessible.
- If both models fail, the application returns a graceful degradation message.

**High API latency**

- Check the FastAPI timeout configuration.
- Inspect LLM response latency.
- Check retrieval performance and database availability.
- Verify that the fallback and retry mechanisms are behaving as expected.

## Rollback Procedures

### Prompt Version Rollback

1. Keep prompt changes in version-controlled source files.
2. Identify the last stable prompt version in Git history.
3. Restore the previous prompt using Git.
4. Run retry tests and RAG evaluation checks.
5. Push the rollback commit.
6. Verify that GitHub Actions passes.
7. Rebuild and redeploy the Docker image.

### Model Version Rollback

1. Identify the previously working primary and fallback model IDs.
2. Restore the previous model configuration in the environment or configuration file.
3. Restart or rebuild the application as appropriate.
4. Test the primary model response.
5. Simulate primary model failure and verify fallback behavior.
6. Check application logs and API responses.

### Docker Deployment Rollback

1. Identify the last known working Docker image or Git commit.
2. Stop the currently running container.
3. Deploy the previous stable image.
4. Supply the required environment variables securely.
5. Verify the health endpoint and `/ask` API.
6. Monitor application logs after recovery.

## Recovery Checklist

- [ ] API service is running.
- [ ] Health endpoint responds successfully.
- [ ] API key authentication works.
- [ ] Rate limiting is functioning.
- [ ] Primary LLM responds successfully.
- [ ] Fallback model is accessible.
- [ ] RAG retrieval returns relevant policy information.
- [ ] GitHub Actions CI pipeline passes.
- [ ] Docker image builds successfully.

## Deployment and Reliability Tools

- FastAPI – API service.
- Docker – Application containerization.
- GitHub Actions – Automated testing and image building.
- Tenacity – Retry handling with exponential backoff and jitter.
- SlowAPI – API rate limiting.
- Groq – Primary and fallback LLM inference.
- ChromaDB – Vector database for document retrieval.

## Conclusion

This runbook provides operational procedures for monitoring, troubleshooting, recovering and rolling back the RAG assistant. It supports reliable deployment through automated testing, containerization, retry handling, fallback models and version-controlled recovery procedures.