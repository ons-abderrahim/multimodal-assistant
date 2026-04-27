# Production Deployment Guide

## Docker (Recommended)

```bash
# Build
docker build -f docker/Dockerfile -t mma:latest .

# Run with GPU (LLaVA)
docker run --gpus all \
  -e MMA_BACKEND=llava \
  -p 8000:8000 \
  -v $(pwd)/checkpoints:/app/checkpoints \
  mma:latest

# Run with API key (GPT-4V)
docker run \
  -e OPENAI_API_KEY=sk-... \
  -e MMA_BACKEND=gpt4v \
  -p 8000:8000 \
  mma:latest
```

## Kubernetes

A minimal `Deployment` + `Service` example:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mma-api
spec:
  replicas: 2
  selector:
    matchLabels:
      app: mma-api
  template:
    metadata:
      labels:
        app: mma-api
    spec:
      containers:
        - name: api
          image: ghcr.io/your-org/multimodal-assistant:latest
          ports:
            - containerPort: 8000
          env:
            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: mma-secrets
                  key: openai-api-key
          resources:
            requests:
              memory: "4Gi"
              cpu: "1"
            limits:
              memory: "8Gi"
              cpu: "4"
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: mma-api
spec:
  selector:
    app: mma-api
  ports:
    - port: 80
      targetPort: 8000
```

## Scaling Considerations

- **LLaVA**: One model per GPU. Scale with multiple GPU nodes; use a load balancer with sticky sessions.
- **GPT-4V**: Stateless API calls — scale horizontally freely. Set `workers: 4` in config.
- **CLIP**: CPU-friendly; scale with `workers` setting and horizontal pods.

## Security

- Set `cors_origins` to your frontend domain in production (not `"*"`)
- Place the API behind a reverse proxy (nginx / Traefik / Cloudflare)
- Use Kubernetes secrets for `OPENAI_API_KEY`
- Enable rate limiting at the proxy layer
