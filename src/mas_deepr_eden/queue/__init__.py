"""Eden worker pool: task board, worker, login-node keeper, CLI.

Design: docs/plan/eden-pipeline.md. board/worker/keeper are stdlib-only (they run
with the system python3 on Eden nodes); cli/schema use pydantic.
"""
