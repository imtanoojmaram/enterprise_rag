import re

def flatten_metadata(record: dict) -> dict:
    # a shallow copy so original dict isn't effected
    flattened = record.copy()
    
    # Extract and remove the 'metadata' dict
    metadata = flattened.pop("metadata", {})
    
    # Merge metadata keys into the top level
    flattened.update(metadata)
    
    return flattened


def format_analytics(plan, execution_results):
    output = []

    for step in plan.steps:
        if step.operation != "metadata_aggregate":
            continue

        result = execution_results[step.step_id]

        if step.aggregation_op == "count_by_folder":
            output.append(
                "Document counts by folder:\n" +
                "\n".join(
                    f"- {folder}: {count}"
                    for folder, count in result.items()
                )
            )

        elif step.aggregation_op == "count_unique_documents":
            output.append(f"Unique document count: {result}")

        elif step.aggregation_op == "list_documents":
            output.append(f"Matching documents: {result}")

    return "\n\n".join(output)


def validate_executable_plan(plan):
    allowed_variables = {"policy_ref"}

    for step in plan.steps:
        references = re.findall(
            r"\{\{(\w+)\.(\w+)\}\}",
            step.query
        )

        for source_step, variable in references:
            if (
                variable not in allowed_variables
                or source_step not in step.depends_on
            ):
                raise ValueError(
                    f"Unsupported reference: {source_step}.{variable}"
                )

def create_trace(query_id, question, caller_role):
    return {
        "query_id" : query_id,
        "query" : question,
        "caller_role" : caller_role,
        "plan" : None,
        "steps" : [],
        "context" : None,
        "answer" : None,
        "verification" : None,
        "latency_ms" : {}
    }