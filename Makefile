IMAGE_NAME := movielens-reco
CONTAINER_NAME := movielens-reco-api
PORT := 8000

.PHONY: build run stop clean restart

build:
	docker build -t $(IMAGE_NAME) .

run:
	docker run --rm --name $(CONTAINER_NAME) -p $(PORT):$(PORT) $(IMAGE_NAME)

stop:
	docker stop $(CONTAINER_NAME) && \
	docker rm $(CONTAINER_NAME)

restart: 
	make stop && \
	make run

clean:
	docker rmi $(IMAGE_NAME)

run-local:
	python3 app.py
