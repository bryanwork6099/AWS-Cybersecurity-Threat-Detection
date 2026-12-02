FROM public.ecr.aws/lambda/python:3.15

COPY requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt

RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY handler.py ${LAMBDA_TASK_ROOT}/handler.py
COPY persistence.py ${LAMBDA_TASK_ROOT}/persistence.py
COPY model.json ${LAMBDA_TASK_ROOT}/model.json
COPY model_metadata.json ${LAMBDA_TASK_ROOT}/model_metadata.json

CMD ["handler.lambda_handler"]
