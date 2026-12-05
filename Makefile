# Shortcuts. On Windows without `make`, copy the command after the colon line.
.PHONY: up down data train promote monitor retrain simulate status test lint logs

up:        ## build and start mlflow + api + ui
	docker compose up -d --build
down:
	docker compose down
data:      ## raw DLD file -> features
	docker compose run --rm pipeline prepare
train:
	docker compose run --rm pipeline train
promote:
	docker compose run --rm pipeline promote
monitor:
	docker compose run --rm pipeline monitor
retrain:   ## what the monthly scheduler runs
	docker compose run --rm pipeline retrain
simulate:  ## replay 2025-26 month by month
	docker compose run --rm pipeline simulate
status:
	docker compose run --rm pipeline status
test:
	pytest -q
lint:
	ruff check .
logs:
	docker compose logs -f api
