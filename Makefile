SHELL := /bin/bash

.PHONY: dev test lint

dev:
	cd backend && uvicorn main:app --reload
	test:
	pytest backend/tests -v

lint:
	black backend
	flake8 backend
	cd frontend && npm run lint

all: dev
