# Deployment guide

The service runs as a single container. Build it with `docker build -t aml-workbench .` from the project root.

Start it with `docker run -p 8000:8000 aml-workbench`. The health endpoint is `GET /api/health`, and it returns 200 when the process is ready.

On startup the service loads the retrieval index and intent model from the `artifacts/` folder. If those files are missing, it builds them from the bundled documents, so the first start takes a few extra seconds.

Set `AML_AGENT_MAX_STEPS` to limit how many tool calls the agent may make for one question. The default is 4.

Rolling updates are safe because the service keeps no state between requests. Run more replicas behind a load balancer to scale out.
