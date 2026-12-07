# P0 backup and restore record

## Source recovery

- Git HEAD is retained as the clean historical anchor.
- `working-tree.patch` preserves tracked modifications relative to HEAD.
- `untracked-files.json` records untracked file hashes so copied source can be checked.
- `baseline-manifest.json` hashes the code, prompts, rubric, tests, dependency list, and Compose inputs used by the current working tree.

## Database and file recovery

On 2026-11-23, the healthy `research-local` database was exported in PostgreSQL custom format and the three full-text volume files were copied into `backup/`. The dump was restored into the temporary isolated database `research_restore_p0` with `--exit-on-error`, then checked before that temporary database was removed.

Restore counts: jobs 10, runs 5, papers 156, fulltext_documents 4.

Backup hashes:

- `research-p0.dump` (4,120,578 bytes): `897b70fc02058ba80db6082abce76e15ba897447e627bfa3bb042a544608953e`
- `afe032...aace.pdf` (593,092 bytes): filename SHA-256 matched file SHA-256.
- `bf1058...94d5.pdf` (429,637 bytes): filename SHA-256 matched file SHA-256.
- `visuals/0941f6...f9d1.png` (45,017 bytes): filename SHA-256 matched file SHA-256.

## Rollback boundary

The current worktree contains pre-existing uncommitted work. Do not use destructive Git cleanup. Rollback of the P1 changes should use a reviewed reverse patch limited to the changed files; rollback of all current work requires the original owner to confirm scope.
