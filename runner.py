import os
from tqdm import tqdm
import json
from copy import deepcopy
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain.chat_models import init_chat_model
from rdflib import Graph
from contextlib import nullcontext

from configs.run_config import RunConfig
from loaders.base_family_loader import get_loader as base_family_get_loader
from loaders.look_up_family_loader import get_loader as look_up_family_get_loader
from loaders.bernhard_loader import get_loader as bernhard_loader
from orchestration.tools import ToolClass
from orchestration.tracing import (
    append_trace,
    init_artifact_files,
    append_usage_metadata,
    append_graph_snapshot,
)
from orchestration.agent import build_agent, TaskState, TaskContext
from prompts.prompt_engine import get_prompt, format_prompt
from models.data_models import TaskEntry
from orchestration.prompt_caching import google_cache, check_gemini

def _build_loader(config: RunConfig):
    """Return an appropriate dataset loader based on `config.dataset.source`.

    The loader yields `TaskEntry` objects consumed by the main loop.
    """
    if config.dataset.source == "custom_family_bench":
        loader = look_up_family_get_loader()
    elif config.dataset.source == "example_run":
        loader = bernhard_loader()
    return loader

def _compute_run_dir(config: RunConfig) -> str:
    """Compute a filesystem directory for this run.

    If `output.run_dir` is provided it is used verbatim; otherwise compose a
    path under `output.base_dir` using `custom_tag` and a filesystem-safe
    model name.
    """
    if config.output.run_dir:
        return config.output.run_dir
    
    custom_tag = config.output.custom_tag
    safe_model = config.model.name.replace("/", "_").replace(":", "_")
    return os.path.join(config.output.base_dir, f"{custom_tag}_{safe_model}")

def run(config: RunConfig):
    """Run the pipeline synchronously over all task entries.

    Main responsibilities:
    - Prepare run directories and tracing
    - Instantiate the dataset loader and iterate entries
    - For each entry: prepare artifacts, build the agent, call the LLMs,
      collect results and write output files (final graph, delta, convo, metadata)
    """
    run_dir = _compute_run_dir(config)
    os.makedirs(run_dir, exist_ok=True)
    trace_path = os.path.join(run_dir, "trace.jsonl")
    append_trace(trace_path, "run.start")

    loader = _build_loader(config)

    append_trace(trace_path, "run.loader_instantiated")

    run_manifest = {
        "run_dir": run_dir,
        "config": config.model_dump(),
        "task_manifests": [],
        "trace": trace_path,
    }

    # Choose the system prompt depending on whether SHACL validation is enabled
    main_system_prompt_path = config.prompts.main_system if config.runtime.shacl_validation else config.prompts.main_system_without_shacl
    main_user_prompt_path = config.prompts.main_user
    main_system_prompt = get_prompt(main_system_prompt_path)
    main_system_msg = SystemMessage(main_system_prompt)

    for i, task_entry in enumerate(tqdm(loader.load(), total=loader.get_total())):
        task_entry: TaskEntry
        # Optionally reuse the same data graph across entries
        if config.runtime.same_data_graph and i > 0:
            task_entry.data_graph = last_data_graph
        init_data_graph = deepcopy(task_entry.data_graph)

        append_trace(trace_path, "run.entry.start", payload={
            "entry_idx": task_entry.entry_id
        })

        # Prepare per-task directories and baseline manifest
        task_dir = os.path.join(run_dir, task_entry.entry_id)
        os.makedirs(task_dir, exist_ok=True)
        artifacts_dir = os.path.join(task_dir, "artifacts")
        init_artifact_files(artifacts_dir)

        task_manifest_path = os.path.join(task_dir, "task_manifest.json")
        results_path = os.path.join(task_dir, "final_data_graph.ttl")
        task_manifest = {
            "entry_id": task_entry.entry_id,
            "done_reason": "",
            "artifacts_dir": artifacts_dir,
            "results": results_path,
            "iterations": 0
        }
        run_manifest["task_manifests"].append(task_manifest_path)

        # Build tools and agent for this task
        tool_obj = ToolClass(task_entry.schema_def, task_entry.data_graph, config.runtime.shacl_validation)
        agent = build_agent(tool_obj)

        # Render and wrap the user prompt
        main_user_prompt = format_prompt(
            main_user_prompt_path,
            data_graph=task_entry.data_graph.serialize(format="turtle"),
            ontology=task_entry.ontology_graph.serialize(format="turtle"),
            input_text=task_entry.input_text
        )
        main_user_msg = HumanMessage(main_user_prompt)

        # Optionally use Google prompt cache when enabled and supported
        use_cache = config.runtime.prompt_caching_enabled and check_gemini(config.model.name)
        cm = google_cache(
            config.model.name,
            main_user_prompt,
            main_user_prompt,
            tool_obj.tools_schemas,
        ) if use_cache else nullcontext()
        with cm as value:
            llm_kwargs = dict(
                model=config.model.name,
                temperature=config.model.temperature,
                max_retries=config.model.max_retries,
            )
            if config.model.max_tokens is not None:
                llm_kwargs["max_tokens"] = config.model.max_tokens
            if use_cache and value:
                llm_kwargs["cached_content"] = value.name
            main_llm = init_chat_model(**llm_kwargs)
            if not use_cache:
                main_llm = main_llm.bind_tools(tool_obj.tools_schemas, tool_choice="any")
            translation_kwargs = {
                "model": config.model.name,
                "temperature": config.model.temperature,
                "max_retries": config.model.max_retries,
            }
            if config.model.max_tokens is not None:
                translation_kwargs["max_tokens"] = config.model.max_tokens
            translation_llm = init_chat_model(**translation_kwargs)

            append_trace(trace_path, "run.entry.agent.invoke", payload={
                "entry_id": task_entry.entry_id,
            })
            messages = [HumanMessage("Start the work.")] if use_cache else [main_system_msg, main_user_msg]
            final_state = agent.invoke(
                input=TaskState(
                    messages=messages,
                    data_graph=task_entry.data_graph,
                    iterations=0,
                    task_manifest=task_manifest
                ),
                context=TaskContext(
                    main_llm=main_llm,
                    translation_llm=translation_llm,
                    entry_id=task_entry.entry_id,
                    input_text=task_entry.input_text,
                    ontology_graph=task_entry.ontology_graph,
                    shacl_graph=task_entry.shacl_graph,
                    tracing_path=trace_path,
                    config=config.model_dump(),
                    artifacts_dir=artifacts_dir
                )
            )

        # Normalize manifest fields and tracing
        task_manifest["done_reason"] = (
            final_state["task_manifest"]["done_reason"] 
            if final_state["task_manifest"]["done_reason"] != ""
            else "llm_finished"
        )
        task_manifest["iterations"] = final_state["iterations"]
        append_trace(trace_path, "run.entry.finish", payload={
            "entry_idx": task_entry.entry_id,
            "done_reason": task_manifest["done_reason"]
        })

        #––––– Dump the results –––––––––––––––––––––––––––––––
        final_state["data_graph"].serialize(format="turtle", destination=results_path)
        last_data_graph = final_state["data_graph"]

        delta_graph_path = os.path.join(task_dir, "delta_graph.ttl")
        delta_graph: Graph = (last_data_graph - init_data_graph)
        delta_graph.namespace_manager = last_data_graph.namespace_manager
        delta_graph.serialize(format="turtle", destination=delta_graph_path)

        append_graph_snapshot(
            artifacts_dir,
            "data_graph",
            final_state["data_graph"].serialize(format="turtle"),
            final_state["iterations"],
            "final_data_graph",
        )
            
        final_messages: list = deepcopy(final_state["messages"])
        if use_cache:
            del final_messages[0]
            final_messages.insert(0, main_user_msg)
            final_messages.insert(0, main_system_msg)
        final_convo = "\n\n".join([msg.pretty_repr() for msg in final_messages])
        with open(f"{artifacts_dir}/convos/final_convo.md", "w", encoding="utf-8") as f:
            f.write(final_convo)

        usage_metadata = [msg.usage_metadata for msg in final_state["messages"] if type(msg) is AIMessage]
        append_usage_metadata(
            artifacts_dir,
            "final",
            {
                "iteration": final_state["iterations"],
                "metadata": usage_metadata,
            },
        )

        with open(task_manifest_path, "w", encoding="utf-8") as f:
            json.dump(task_manifest, f, indent=4)

    with open(f"{run_dir}/run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(run_manifest, f, indent=4)
