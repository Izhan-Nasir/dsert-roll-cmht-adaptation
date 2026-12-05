# Tool inventory

Inspected 2026-12-05, Asia/Karachi. The configured server matches Kaggle’s official remote endpoint `https://www.kaggle.com/mcp`. The session exposes 76 Kaggle operations. A read-only quota call succeeded under the connected account. [Kaggle MCP documentation](https://www.kaggle.com/docs/mcp)

## Capabilities for this study

“Supported” indicates a matching interface. The evidence column distinguishes observed behavior from untested requests. “Partly supported” indicates a concrete gap in the end-to-end workflow.

| Need | Status | Evidence and operational consequence |
|---|---|---|
| Save and update a private notebook or script | Supported and tested | MCP saved two private CPU notebooks. Updating the second preserved its kernel ID and created immutable versions. Metadata confirmed privacy, internet and disabled accelerators. |
| Attach data and prior notebook outputs | UI attachment and reuse verified; MCP-only attachment failed | Consumer v4 read its private producer through an attachment made in the UI. Its 125,544-byte manifest matched the pinned SHA-256. Both MCP attachment field variants had produced an empty input directory on earlier runs. Dataset attachment through MCP remains unproved. [Verification record](runs/intake-feasibility-20261205/attachment-verification.json) |
| Create/version a private dataset | Partly supported | The schema exposes a file-upload initializer and metadata editing. No dataset-create or commit-new-version call is exposed. Prefer owner-private notebook outputs produced entirely on Kaggle. If a private dataset is needed, ask about creating it from a Kaggle output in the UI. |
| Start, poll and diagnose | Supported and tested | Private SaveAndRunAll worked. Status reached COMPLETE and list_notebook_session_output returned structured stdout and stderr. Failures can be captured as small JSON diagnostics. |
| Retrieve small outputs | Partly supported | The private producers returned named output files and their summaries in stdout. Record selected small summaries locally. Individual output downloads return a URL and take no destination. Keep signed URLs out of reports. |
| Request accelerator, internet and persistence | Partly supported | MCP enabled internet without a UI step. A private CPU session reached upstream file bytes and had 20,940,541,952 bytes free in working storage. Kaggle documents a 20 GB saved-output limit. Producer outputs survived completion. Automatic private mounting failed in the consumer. GPU model and timeout are pending a GPU smoke test. [Kaggle notebook limits](https://www.kaggle.com/docs/notebooks) |
| Cancel a run | Supported by schema | `cancel_notebook_session` takes a numeric session ID. Test ID capture and version-to-session mapping on an approved smoke run before relying on cancellation. |
| Check quota | Supported and tested | `get_accelerator_quota` returned 108,000 GPU seconds (30 h) allowed, zero used and zero reserved. Next refresh returned as 2026-12-12 at 05:00 PKT. Recheck before each batch. |

Initial read-only probes used published Iris and Titanic resources. The collaborator subsequently authorized short private, internet-enabled CPU feasibility notebooks. Only metadata and small verification samples were read inside Kaggle. The local workspace received small summaries.

## Other available tools

The local Windows PowerShell execution tool, Git, ripgrep, Python 3.12 and Git for Windows’ bundled `pdftotext.exe` were available. The GitHub connector read project metadata and upstream source at a commit. Public HTTP metadata queries worked for GitHub and Hugging Face with sandbox network approval. Web search exposed the original FRDR archive listing. This workspace has no local CUDA execution per the project brief.

The runtime also exposes patching, terminal input, image viewing/generation, public web queries, clocks, workspace resource discovery, user prompts, goals, browser/desktop control and agent coordination. The project uses one agent. All MCP names are expanded by concatenating each prefix with a listed suffix. Availability describes this session only.

<details>
<summary>Complete MCP tool catalogue (260 discovered names plus 2 desktop-control entry points)</summary>

**`mcp__kaggle__` (76)**

`authorize`, `cancel_notebook_session`, `create_benchmark_arena_settings`, `create_benchmark_task_from_prompt`, `create_code_competition_submission`, `create_model`, `create_notebook_session`, `download_competition_data_file`, `download_competition_data_files`, `download_competition_leaderboard`, `download_competition_submission`, `download_dataset`, `download_hackathon_write_ups`, `download_model_variation_version`, `download_notebook_output`, `download_notebook_output_zip`, `get_accelerator_quota`, `get_benchmark_arena_settings`, `get_benchmark_leaderboard`, `get_competition`, `get_competition_data_files_summary`, `get_competition_leaderboard`, `get_competition_submission`, `get_dataset_files_summary`, `get_dataset_info`, `get_dataset_metadata`, `get_dataset_status`, `get_episode_agent_logs`, `get_episode_replay`, `get_forum`, `get_forum_topic`, `get_hackathon_overview`, `get_hackathon_write_up`, `get_model`, `get_model_variation`, `get_notebook_info`, `get_notebook_session_status`, `get_resolved_writeup_links`, `get_user_profile`, `get_writeup`, `get_writeup_by_slug`, `get_writeup_by_topic`, `list_benchmark_arena_combinations`, `list_competition_data_files`, `list_competition_data_tree_files`, `list_competition_pages`, `list_competition_topics`, `list_dataset_files`, `list_dataset_tree_files`, `list_forum_topics`, `list_forums`, `list_hackathon_tracks`, `list_hackathon_write_ups`, `list_model_variation_version_files`, `list_model_variation_versions`, `list_model_variations`, `list_models`, `list_notebook_files`, `list_notebook_session_output`, `list_submission_episodes`, `list_team_public_submissions`, `list_topic_messages`, `save_notebook`, `search_competition_submissions`, `search_competitions`, `search_content`, `search_datasets`, `search_notebooks`, `start_competition_submission_upload`, `submit_to_competition`, `update_benchmark_arena_combinations`, `update_benchmark_arena_settings`, `update_dataset_metadata`, `update_model`, `update_model_variation`, `upload_dataset_file`.

**`mcp__codex_apps__github_` (89)**

`add_comment_to_issue`, `add_issue_assignees`, `add_issue_labels`, `add_reaction_to_issue_comment`, `add_reaction_to_pr`, `add_reaction_to_pr_review_comment`, `add_review_to_pr`, `compare_commits`, `convert_pull_request_to_draft`, `create_blob`, `create_branch`, `create_commit`, `create_file`, `create_issue`, `create_pull_request`, `create_tree`, `delete_file`, `dismiss_pull_request_review`, `download_user_content`, `download_workflow_artifact`, `enable_auto_merge`, `fetch`, `fetch_blob`, `fetch_commit`, `fetch_commit_workflow_runs`, `fetch_file`, `fetch_issue`, `fetch_issue_comments`, `fetch_pr`, `fetch_pr_comments`, `fetch_pr_file_patch`, `fetch_pr_patch`, `fetch_workflow_job_logs`, `fetch_workflow_job_steps`, `fetch_workflow_run_artifacts`, `fetch_workflow_run_jobs`, `get_commit_combined_status`, `get_issue_comment_reactions`, `get_pr_diff`, `get_pr_info`, `get_pr_reactions`, `get_pr_review_comment_reactions`, `get_profile`, `get_repo`, `get_repo_collaborator_permission`, `get_user_login`, `get_users_recent_prs_in_repo`, `label_pr`, `list_installations`, `list_installed_accounts`, `list_pr_changed_filenames`, `list_pull_request_review_threads`, `list_pull_request_reviews`, `list_recent_issues`, `list_repositories`, `list_repositories_by_affiliation`, `list_repositories_by_installation`, `list_user_org_memberships`, `list_user_orgs`, `lock_issue_conversation`, `mark_pull_request_ready_for_review`, `merge_pull_request`, `remove_issue_assignees`, `remove_issue_label`, `remove_pull_request_reviewers`, `remove_reaction_from_issue_comment`, `remove_reaction_from_pr`, `remove_reaction_from_pr_review_comment`, `reply_to_review_comment`, `request_pull_request_reviewers`, `rerun_failed_workflow_run_jobs`, `rerun_workflow_job`, `resolve_review_thread`, `search`, `search_branches`, `search_commits`, `search_installed_repositories_streaming`, `search_installed_repositories_v2`, `search_issues`, `search_prs`, `search_repositories`, `unlock_issue_conversation`, `unresolve_review_thread`, `update_file`, `update_issue`, `update_issue_comment`, `update_pull_request`, `update_ref`, `update_review_comment`.

**`mcp__codex_apps__chatgpt_space_` (40)**

`attach_automation_to_page`, `create_page`, `create_page_visualization`, `create_space`, `create_template`, `duplicate_page`, `edit_page`, `edit_page_metadata`, `find_pages`, `get_artifact_execution_status`, `get_page_sharing`, `get_presentation_import_status`, `get_sharing_availability`, `get_space`, `get_space_sharing`, `inspect_page_reference`, `list_page_automations`, `list_page_comments`, `list_pages`, `list_spaces`, `manage_page_comment`, `move_page`, `patch_page`, `progress_update`, `read_page`, `read_page_changes`, `read_page_reference`, `read_page_transcript`, `reply_page_comment`, `search_page_file_references`, `search_sharing_recipients`, `search_templates`, `submit_presentation_import`, `trash_page`, `trash_space`, `update_page_sharing`, `update_space_sharing`, `upload_artifact_images`, `use_native_template`, `write_page_reference`.

**`mcp__codex_apps__codex_document_control_` (3)**

`execute_document_command`, `get_document_tool_schemas`, `list_document_sessions`.

**`mcp__codex_apps__hotline_` (1)**

`get_local_hotline`.

**`mcp__codex_apps__pets_` (11)**

`adopt`, `create_pet`, `delete_pet`, `get_pet_download_link`, `list_pets`, `prepare_pet_upload`, `select_pet`, `share_pet`, `unshare_pet`, `update_pet`, `validate_pet_spritesheet`.

**`mcp__codex_apps__plugin_management_` (7)**

`get_app_permissions`, `get_plugin_dependencies`, `list_available_workspace_connections`, `list_workspace_connection_requests`, `search_plugins`, `suggest_plugins`, `uninstall_app`.

**`mcp__codex_apps__search_service_` (1)**

`web_run`.

**`mcp__codex_apps__sites_` (29)**

`add_custom_domain`, `change_site_slug`, `create_schedule`, `create_site`, `create_source_repository_write_credential`, `deploy_private_site_version`, `deploy_site_version`, `generate_siwc_bypass_token`, `get_deployment_status`, `get_environment_variables`, `get_site`, `get_site_version`, `get_site_worker_logs`, `list_available_access_groups`, `list_custom_domains`, `list_plugin_eligibility`, `list_site_versions`, `list_sites`, `read_database_overview`, `read_database_table_rows`, `refresh_custom_domain_status`, `remix_site`, `remove_custom_domain`, `save_site_version`, `save_version_and_deploy_private`, `search_sites`, `update_environment_variables`, `update_site_access`, `update_site_metadata`.

**`mcp__node_repl__` (3)**

`js`, `js_add_node_module_dir`, `js_reset`.

**`mcp__cua_repl.` (2 direct entry points)**

`js`, `js_reset`.

</details>

<details>
<summary>Other runtime entry points</summary>

**Nested tools** — `apply_patch`, `clock__curr_time`, `create_goal`, `exec_command`, `get_goal`, `image_gen__imagegen`, `list_mcp_resource_templates`, `list_mcp_resources`, `read_mcp_resource`, `update_goal`, `view_image`, `web__run`, `write_stdin`.

**Direct wrappers** — `functions.exec`, `functions.wait`, `functions.request_user_input` (Plan mode), `functions.request_user_input_async`, `functions.send_message_to_user_async`, `clock.sleep`, and `collaboration.{spawn_agent,send_message,followup_task,list_agents,wait_agent,interrupt_agent}`.

</details>
