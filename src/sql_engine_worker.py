"""Standalone worker entrypoint for isolated SQL query execution.

Launched by ``src.sql_engine`` as ``python -m src.sql_engine_worker <fd> <callable>``.
Using a dedicated importable ``__main__`` module avoids replaying the parent
application's entrypoint (no ``multiprocessing.spawn`` internals patched).
"""

from __future__ import annotations

import importlib
import multiprocessing.connection
import os
import sys

DEFAULT_WORKER_CALLABLE = "src.sql_engine_worker:run_sql_task"


def run_sql_task(conn: multiprocessing.connection.Connection) -> None:
    """Receive one pickled task, execute it in-process, and send one response."""
    from src import sql_engine

    task = _recv_message(conn, None, None)
    if task is None:
        return
    df, sql, max_rows, table_name = task

    try:
        payload = sql_engine._run_query_in_worker(
            df=df,
            sql=sql,
            max_rows=max_rows,
            table_name=table_name,
        )
        response = {"status": "ok", "payload": payload}
    except sql_engine.SqlEngineError as exc:
        response = {"status": "error", "error": exc.error.to_dict()}
    except Exception as exc:  # noqa: BLE001 - mapped to structured user error
        response = {
            "status": "error",
            "error": sql_engine._map_exception(exc, sql, table_name).to_dict(),
        }

    _send_message(conn, response)


def _recv_message(conn: multiprocessing.connection.Connection, proc: object, deadline: float | None):
    """Read one framed pickled task payload using the shared protocol."""
    from src import sql_engine

    status, payload = sql_engine._recv_framed_message(conn, proc, deadline)
    if status != "ok":
        raise EOFError("SQL worker could not receive the query task.")
    return payload


def _send_message(conn: multiprocessing.connection.Connection, message: object) -> None:
    from src import sql_engine

    sql_engine._send_framed_message(conn, message, deadline=None)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit("usage: python -m src.sql_engine_worker <fd> <module:callable>")
    fd = int(argv[0])
    callable_path = argv[1]
    module_name, _, func_name = callable_path.partition(":")
    if not module_name or not func_name:
        raise SystemExit("invalid worker callable format")

    worker_fn = getattr(importlib.import_module(module_name), func_name)
    conn = multiprocessing.connection.Connection(fd)
    os.set_blocking(conn.fileno(), False)
    try:
        worker_fn(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
