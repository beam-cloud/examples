from beam import task_queue


@task_queue(
    cpu=1.0,
    memory=128,
)
def multiply(**inputs):
    result = inputs["x"] * 2
    return {"result": result}


if __name__ == "__main__":
    # Interactively enqueue a task without deploying
    multiply.put(x=1)
