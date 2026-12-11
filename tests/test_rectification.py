import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
from unittest import mock

import budget_checker
import rectification_system
import rectifier
import usage_tracker
from patch_engine import Patch, apply_patches, parse_patches, strip_annotations


class PatchEngineTests(unittest.TestCase):
    def test_patch_parser_accepts_string_paragraph_ids(self):
        response = {
            "edits": [
                {
                    "para_id": "P0",
                    "find": "wrong",
                    "replace": "right",
                    "error_type": "factual_detail",
                    "source_evidence": "right",
                }
            ]
        }

        patches = parse_patches(response, "right")

        self.assertEqual(patches[0].para_id, 0)

    def test_patch_response_requires_verbatim_source_evidence(self):
        response = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "63 million",
                    "replace": "165 million",
                    "error_type": "numeric_date",
                    "source_evidence": "165 million square kilometers",
                }
            ]
        }

        patches = parse_patches(
            response,
            "The Pacific Ocean covers 165 million square kilometers.",
        )

        self.assertEqual(len(patches), 1)
        with self.assertRaisesRegex(ValueError, "not verbatim"):
            parse_patches(response, "The Pacific Ocean is very large.")

    def test_final_validation_discards_bad_evidence_without_losing_valid_edits(self):
        payload = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "wrong fact",
                    "replace": "unsupported",
                    "error_type": "factual_detail",
                    "source_evidence": "paraphrased evidence",
                },
                {
                    "para_id": 1,
                    "find": "63 million",
                    "replace": "165 million",
                    "error_type": "numeric_date",
                    "source_evidence": "165 million square kilometers",
                },
            ]
        }
        output = io.StringIO()

        with redirect_stdout(output):
            patches = parse_patches(
                payload,
                "The ocean covers 165 million square kilometers.",
                discard_invalid_evidence=True,
            )

        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0].find, "63 million")
        self.assertIn("Discarded edit 0", output.getvalue())

    def test_final_validation_discards_replacement_not_present_in_source(self):
        payload = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "the family was disappointed",
                    "replace": "the family praised the film",
                    "error_type": "factual_detail",
                    "source_evidence": "raised concerns over freedom of expression",
                }
            ]
        }
        output = io.StringIO()

        with redirect_stdout(output):
            patches = parse_patches(
                payload,
                "The association raised concerns over freedom of expression.",
                discard_unsupported_replacements=True,
            )

        self.assertEqual(patches, [])
        self.assertIn("replacement is not present in the source", output.getvalue())

    def test_patch_parser_accepts_source_grounded_sentence_replacement(self):
        source_sentence = (
            "The organizers confirmed that the event took place on Friday, "
            "with officials reporting that the venue remained open throughout "
            "the afternoon and no injuries were recorded."
        )
        response = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "The event was cancelled after several people were injured.",
                    "replace": source_sentence,
                    "error_type": "factual_detail",
                    "source_evidence": source_sentence,
                }
            ]
        }

        patches = parse_patches(response, source_sentence)

        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0].replace, source_sentence)

    def test_trivial_filter_keeps_material_word_changes(self):
        edits = [
            ("5-3", "53"),
            ("Rashid Khan", "rashid khan"),
            ("1,200 cc", "1,200cc"),
            ("new phone", "phone"),
        ]
        for find_text, replacement in edits:
            with self.subTest(find=find_text, replace=replacement):
                payload = {
                    "edits": [
                        {
                            "para_id": 0,
                            "find": find_text,
                            "replace": replacement,
                            "error_type": "factual_detail",
                            "source_evidence": replacement,
                        }
                    ]
                }
                self.assertEqual(len(parse_patches(payload, replacement)), 1)

    def test_trivial_filter_still_drops_hyphen_typography(self):
        payload = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "3,000-nits",
                    "replace": "3,000nits",
                    "error_type": "factual_detail",
                    "source_evidence": "3,000nits",
                }
            ]
        }

        self.assertEqual(len(parse_patches(payload, "3,000nits")), 0)

    def test_delete_patch_preserves_surrounding_double_spaces_and_punctuation(self):
        payload = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "citing a fabricated claim",
                    "replace": "",
                    "error_type": "hallucinated_claim",
                    "source_evidence": "NOT_IN_SOURCE",
                }
            ]
        }
        patches = parse_patches(payload)

        result, warnings = apply_patches(
            "He agreed, citing a fabricated claim.  Next sentence.\r\n",
            patches,
        )

        self.assertEqual(result, "He agreed.  Next sentence.\r\n")
        self.assertEqual(warnings, [])

    def test_patch_application_rejects_new_repeated_words_and_bad_article(self):
        examples = [
            (
                "The event was in June.",
                "June",
                "in September",
                "in September",
            ),
            (
                "The phone has a titanium build.",
                "titanium",
                "aluminum",
                "an aluminum build",
            ),
        ]
        for original, find_text, replacement, evidence in examples:
            with self.subTest(replacement=replacement):
                payload = {
                    "edits": [
                        {
                            "para_id": 0,
                            "find": find_text,
                            "replace": replacement,
                            "error_type": "factual_detail",
                            "source_evidence": evidence,
                        }
                    ]
                }
                patches = parse_patches(payload, evidence)
                result, warnings = apply_patches(original, patches)

                self.assertEqual(result, original)
                self.assertTrue(warnings)

    def test_annotation_stripping_preserves_existing_line_endings(self):
        text = "Article text.\r\n\r\n**Error Annotations:**\r\n[{\"error\":\"x\"}]\r\n"

        self.assertEqual(strip_annotations(text), "Article text.\r\n")

    def test_patch_evidence_allows_source_line_wraps(self):
        response = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "wrong",
                    "replace": "true fact",
                    "error_type": "factual_detail",
                    "source_evidence": "the true fact",
                }
            ]
        }

        patches = parse_patches(response, "the\ntrue fact")

        self.assertEqual(len(patches), 1)

    def test_patch_evidence_normalizes_unicode_punctuation_and_markdown(self):
        response = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "wrong",
                    "replace": "trip",
                    "error_type": "factual_detail",
                    "source_evidence": (
                        "victim's trip-reported by the Times of India-was noted."
                    ),
                }
            ]
        }

        patches = parse_patches(
            response,
            "Victim’s trip—reported by the _Times of India_—was noted.",
        )

        self.assertEqual(len(patches), 1)

    def test_not_in_source_is_only_valid_for_hallucination_deletions(self):
        response = {
            "edits": [
                {
                    "para_id": 0,
                    "find": "invented claim",
                    "replace": "",
                    "error_type": "hallucinated_claim",
                    "source_evidence": "NOT_IN_SOURCE",
                }
            ]
        }
        self.assertEqual(len(parse_patches(response)), 1)

        response["edits"][0]["replace"] = "a replacement"
        with self.assertRaisesRegex(ValueError, "only to delete"):
            parse_patches(response)

        response["edits"].append(
            {
                "para_id": 0,
                "find": "died",
                "replace": "is undergoing treatment",
                "error_type": "logic_reversal",
                "source_evidence": "is undergoing treatment",
            }
        )
        with redirect_stdout(io.StringIO()):
            patches = parse_patches(
                response,
                "She is undergoing treatment.",
                discard_invalid_not_in_source=True,
            )
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0].replace, "is undergoing treatment")


class RectificationSystemTests(unittest.TestCase):
    def test_critic_failure_propagates_instead_of_keeping_unreviewed_patches(self):
        patch = parse_patches(
            {
                "edits": [
                    {
                        "para_id": 0,
                        "find": "wrong",
                        "replace": "right",
                        "error_type": "factual_detail",
                        "source_evidence": "right",
                    }
                ]
            },
            "right",
        )[0]
        with mock.patch.object(
            rectification_system,
            "_call_llm",
            side_effect=RuntimeError("critic unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "critic unavailable"):
                rectification_system._filter_patches_with_critic(
                    "wrong", "right", [patch]
                )

    def test_critic_rejects_malformed_edit_indices(self):
        patch = parse_patches(
            {
                "edits": [
                    {
                        "para_id": 0,
                        "find": "wrong",
                        "replace": "right",
                        "error_type": "factual_detail",
                        "source_evidence": "right",
                    }
                ]
            },
            "right",
        )[0]
        with mock.patch.object(
            rectification_system,
            "_call_llm",
            return_value='{"keep_indices": ["0"]}',
        ):
            with self.assertRaisesRegex(ValueError, "invalid edit index"):
                rectification_system._filter_patches_with_critic(
                    "wrong", "right", [patch]
                )

    def test_openai_compatible_request_uses_configured_api_key_base_and_temperature(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content='{"edits": []}'))
            ]
        )
        with (
            mock.patch.object(rectification_system, "LLM_API_KEY", "test-key"),
            mock.patch.object(
                rectification_system, "LLM_MODEL_NAME", "groq/openai/gpt-oss-120b"
            ),
            mock.patch.object(
                rectification_system,
                "LLM_API_BASE",
                "https://api.groq.com/openai/v1",
            ),
            mock.patch.object(
                rectification_system.litellm,
                "completion",
                return_value=response,
            ) as completion,
            mock.patch.object(rectification_system, "REASONING_EFFORT", "high"),
            mock.patch.object(rectification_system, "record_usage") as record_usage,
        ):
            result = rectification_system._call_llm([])

        self.assertEqual(result, '{"edits": []}')
        self.assertEqual(completion.call_args.kwargs["model"], "groq/openai/gpt-oss-120b")
        self.assertEqual(completion.call_args.kwargs["api_key"], "test-key")
        self.assertEqual(
            completion.call_args.kwargs["api_base"],
            "https://api.groq.com/openai/v1",
        )
        self.assertEqual(completion.call_args.kwargs["temperature"], 0.0)
        self.assertEqual(completion.call_args.kwargs["reasoning_effort"], "high")
        record_usage.assert_called_once()

    def test_llm_call_retries_json_validation_failure_without_response_format(self):
        class BadRequest(Exception):
            status_code = 400

        response = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content='{"edits": []}'))
            ]
        )
        with (
            mock.patch.object(rectification_system, "LLM_API_KEY", "test-key"),
            mock.patch.object(
                rectification_system.litellm,
                "completion",
                side_effect=[
                    BadRequest("json_validate_failed"),
                    response,
                ],
            ) as completion,
            mock.patch.object(rectification_system, "record_usage"),
        ):
            result = rectification_system._call_llm([])

        self.assertEqual(result, '{"edits": []}')
        self.assertEqual(completion.call_count, 2)
        self.assertIn("response_format", completion.call_args_list[0].kwargs)
        self.assertNotIn("response_format", completion.call_args_list[1].kwargs)

    def test_run_strips_annotations_before_sending_text_to_llm(self):
        response = '{"edits": []}'
        article = (
            "The article body.\r\n\r\n"
            "**Error Annotations:**\r\n[{\"error\":\"answer key\"}]\r\n"
        )
        with mock.patch.object(
            rectification_system, "_call_llm", return_value=response
        ) as call_llm:
            result = rectification_system.run(article, "Source evidence.")

        user_prompt = call_llm.call_args.args[0][1]["content"]
        self.assertNotIn("Error Annotations", user_prompt)
        self.assertNotIn("answer key", user_prompt)
        self.assertEqual(result, "The article body.\r\n")

    def test_run_applies_a_minimal_grounded_edit_and_audits_it(self):
        responses = [
            json.dumps(
                {
                    "edits": [
                        {
                            "para_id": 0,
                            "find": "63 million",
                            "replace": "165 million",
                            "error_type": "numeric_date",
                            "source_evidence": "165 million square kilometers",
                        }
                    ]
                }
            ),
            json.dumps({"keep_indices": [0]}),
        ]
        with mock.patch.object(
            rectification_system, "_call_llm", side_effect=responses
        ):
            result = rectification_system.run(
                "The Pacific Ocean covers 63 million square kilometers.\n",
                "The Pacific Ocean covers 165 million square kilometers.",
            )

        self.assertEqual(
            result,
            "The Pacific Ocean covers 165 million square kilometers.\n",
        )

    def test_run_processes_sections_and_preserves_global_line_ids(self):
        long_first_section = "The date is June." + (" source-neutral" * 110)
        ai_text = (
            f"# Report\n{long_first_section}\n\n"
            "## Counts\nThere were 63 people.\n"
        )
        responses = [
            json.dumps(
                {
                    "edits": [
                        {
                            "para_id": 1,
                            "find": "June",
                            "replace": "September",
                            "error_type": "numeric_date",
                            "source_evidence": "September",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "edits": [
                        {
                            "para_id": 4,
                            "find": "63 people",
                            "replace": "165 people",
                            "error_type": "numeric_date",
                            "source_evidence": "165 people",
                        }
                    ]
                }
            ),
            json.dumps({"keep_indices": [0, 1]}),
        ]
        with mock.patch.object(
            rectification_system,
            "_call_llm",
            side_effect=responses,
        ):
            result = rectification_system.run(
                ai_text,
                "The date is September. The count is 165 people.",
            )

        expected = ai_text.replace("June", "September").replace("63", "165")
        self.assertEqual(result, expected)

    def test_extract_maps_local_section_ids_to_original_lines(self):
        response = json.dumps(
            {
                "edits": [
                    {
                        "para_id": 1,
                        "find": "June",
                        "replace": "September",
                        "error_type": "numeric_date",
                        "source_evidence": "September",
                    }
                ]
            }
        )
        with mock.patch.object(
            rectification_system,
            "_call_llm",
            return_value=response,
        ):
            patches = rectification_system._extract_validated_patches(
                "Heading\nThe date is June.\n",
                "The date is September.",
                line_ids=[5, 6],
            )

        self.assertEqual([patch.para_id for patch in patches], [6])

    def test_run_retries_full_article_if_all_sections_fail(self):
        patch = Patch(
            para_id=0,
            find="June",
            replace="September",
            error_type="numeric_date",
            source_evidence="September",
        )
        with mock.patch.object(
            rectification_system,
            "_split_article_sections",
            return_value=[("The date is June.\n", [0])],
        ), mock.patch.object(
            rectification_system,
            "_extract_validated_patches",
            side_effect=[RuntimeError("invalid section response"), [patch]],
        ) as extract:
            result = rectification_system.run(
                "The date is June.\n",
                "The date is September.",
                enable_critic=False,
            )

        self.assertEqual(result, "The date is September.\n")
        self.assertEqual(extract.call_count, 2)

    def test_critic_can_keep_minimal_edit_from_sentence_level_proposals(self):
        response = json.dumps(
            {
                "edits": [
                    {
                        "para_id": 0,
                        "find": "63",
                        "replace": "65",
                        "error_type": "numeric_date",
                        "source_evidence": "65 million",
                    },
                    {
                        "para_id": 0,
                        "find": "It was low in 2022.",
                        "replace": "It was high in 2023.",
                        "error_type": "factual_detail",
                        "source_evidence": "It was high in 2023.",
                    },
                ]
            }
        )
        output = io.StringIO()
        with (
            mock.patch.object(
                rectification_system,
                "_call_llm",
                side_effect=[
                    response,
                    '{"keep_indices": [0]}',
                ],
            ) as call_llm,
            redirect_stdout(output),
        ):
            result = rectification_system.run(
                "Revenue was 63 million. It was low in 2022.\n",
                "Revenue was 65 million. It was high in 2023.",
            )

        self.assertEqual(result, "Revenue was 65 million. It was low in 2022.\n")
        self.assertEqual(call_llm.call_count, 2)

    def test_run_keeps_validated_edits_if_critic_call_fails(self):
        extraction = json.dumps(
            {
                "edits": [
                    {
                        "para_id": 0,
                        "find": "63 million",
                        "replace": "165 million",
                        "error_type": "numeric_date",
                        "source_evidence": "165 million square kilometers",
                    }
                ]
            }
        )
        output = io.StringIO()
        with (
            mock.patch.object(
                rectification_system,
                "_call_llm",
                side_effect=[extraction, RuntimeError("critic unavailable")],
            ),
            redirect_stdout(output),
        ):
            result = rectification_system.run(
                "The Pacific Ocean covers 63 million square kilometers.\n",
                "The Pacific Ocean covers 165 million square kilometers.",
            )

        self.assertIn("165 million", result)
        self.assertIn("keeping pass-1 edits", output.getvalue())

    def test_final_retry_keeps_safe_edits_and_discards_grammar_breaking_edit(self):
        response = json.dumps(
            {
                "edits": [
                    {
                        "para_id": 0,
                        "find": "June",
                        "replace": "in September",
                        "error_type": "numeric_date",
                        "source_evidence": "in September",
                    },
                    {
                        "para_id": 0,
                        "find": "63 million",
                        "replace": "165 million",
                        "error_type": "numeric_date",
                        "source_evidence": "165 million",
                    },
                ]
            }
        )
        output = io.StringIO()
        with (
            mock.patch.object(
                rectification_system,
                "_call_llm",
                side_effect=[
                    response,
                    response,
                    response,
                    '{"keep_indices": [0]}',
                ],
            ),
            redirect_stdout(output),
        ):
            result = rectification_system.run(
                "The event was in June. The number was 63 million.\n",
                "The event was in September. The number was 165 million.",
            )

        self.assertEqual(
            result,
            "The event was in June. The number was 165 million.\n",
        )
        self.assertIn("Discarded unsafe edit", output.getvalue())

    def test_run_retries_once_when_evidence_is_not_verbatim(self):
        invalid = json.dumps(
            {
                "edits": [
                    {
                        "para_id": 0,
                        "find": "63 million",
                        "replace": "165 million",
                        "error_type": "numeric_date",
                        "source_evidence": "The ocean covers 165 million",
                    }
                ]
            }
        )
        corrected = json.dumps(
            {
                "edits": [
                    {
                        "para_id": 0,
                        "find": "63 million",
                        "replace": "165 million",
                        "error_type": "numeric_date",
                        "source_evidence": "165 million square kilometers",
                    }
                ]
            }
        )
        with mock.patch.object(
            rectification_system,
            "_call_llm",
            side_effect=[invalid, corrected, '{"keep_indices": [0]}'],
        ) as call_llm:
            result = rectification_system.run(
                "The Pacific Ocean covers 63 million square kilometers.\n",
                "The Pacific Ocean covers 165 million square kilometers.",
            )

        self.assertIn("165 million", result)
        self.assertEqual(call_llm.call_count, 3)

    def test_run_rejects_missing_source(self):
        with self.assertRaisesRegex(ValueError, "Source article content is required"):
            rectification_system.run("Article text", "")


class RectifierIntegrationTests(unittest.TestCase):
    def test_rectifier_preserves_crlf_and_strips_annotations_on_save(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "source.txt"
            ai_path = root / "ai.txt"
            output_path = root / "output.txt"
            mapping_path = root / "article_mapping.json"
            ai_path.write_bytes(b"Generated text.\r\n")
            source_path.write_bytes(b"Ground truth.\r\n")
            mapping_path.write_text(
                json.dumps(
                    [
                        {
                            "article_id": "article_test",
                            "source_file": str(source_path),
                            "ai_generated_file": str(ai_path),
                            "rectified_file": str(output_path),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with mock.patch.object(rectifier, "MAPPING_PATH", mapping_path):
                self.assertEqual(
                    rectifier.get_ai_generated_article("article_test"),
                    "Generated text.\r\n",
                )
                rectifier.save_rectified_article(
                    "article_test",
                    "Corrected text.\r\n\r\n**Error Annotations:**\r\n[{}]\r\n",
                )

            self.assertEqual(output_path.read_bytes(), b"Corrected text.\r\n")

    def test_rectify_article_reads_both_inputs_and_saves_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "source.txt"
            ai_path = root / "ai.txt"
            output_path = root / "output.txt"
            mapping_path = root / "article_mapping.json"
            source_path.write_text("Ground truth", encoding="utf-8")
            ai_path.write_text("Generated text", encoding="utf-8")
            mapping_path.write_text(
                json.dumps(
                    [
                        {
                            "article_id": "article_test",
                            "source_file": str(source_path),
                            "ai_generated_file": str(ai_path),
                            "rectified_file": str(output_path),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with mock.patch.object(rectifier, "MAPPING_PATH", mapping_path), mock.patch.object(
                rectifier, "run", return_value="Corrected text"
            ) as run:
                result = rectifier.rectify_article("article_test")

            self.assertEqual(result, "Corrected text")
            self.assertEqual(output_path.read_text(encoding="utf-8"), "Corrected text")
            run.assert_called_once_with(
                "Generated text",
                source_content="Ground truth",
            )

    def test_batch_saves_original_text_when_rectification_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ai_path = root / "ai.txt"
            output_path = root / "output.txt"
            ai_path.write_text("Original AI text", encoding="utf-8")
            mapping = {
                "article_id": "article_test",
                "ai_generated_file": str(ai_path),
                "rectified_file": str(output_path),
            }

            with mock.patch.object(
                rectifier, "rectify_article", side_effect=RuntimeError("API unavailable")
            ):
                exit_status = rectifier._process_articles([mapping])

            self.assertEqual(exit_status, 0)
            self.assertEqual(output_path.read_text(encoding="utf-8"), "Original AI text")

    def test_main_returns_zero_when_fallback_is_saved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ai_path = root / "ai.txt"
            output_path = root / "output.txt"
            mapping_path = root / "article_mapping.json"
            ai_path.write_text("Original AI text", encoding="utf-8")
            mapping_path.write_text(
                json.dumps(
                    [
                        {
                            "article_id": "article_test",
                            "source_file": str(root / "source.txt"),
                            "ai_generated_file": str(ai_path),
                            "rectified_file": str(output_path),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(rectifier, "MAPPING_PATH", mapping_path),
                mock.patch.object(
                    rectifier,
                    "rectify_article",
                    side_effect=RuntimeError("API unavailable"),
                ),
                redirect_stdout(io.StringIO()),
            ):
                result = rectifier.main(["rectify-all"])

            self.assertEqual(result, 0)
            self.assertEqual(output_path.read_text(encoding="utf-8"), "Original AI text")

    def test_main_returns_nonzero_when_fallback_cannot_be_saved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ai_path = root / "ai.txt"
            mapping_path = root / "article_mapping.json"
            ai_path.write_text("Original AI text", encoding="utf-8")
            mapping_path.write_text(
                json.dumps(
                    [
                        {
                            "article_id": "article_test",
                            "source_file": str(root / "source.txt"),
                            "ai_generated_file": str(ai_path),
                            "rectified_file": str(root / "output.txt"),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(rectifier, "MAPPING_PATH", mapping_path),
                mock.patch.object(
                    rectifier,
                    "rectify_article",
                    side_effect=RuntimeError("API unavailable"),
                ),
                mock.patch.object(
                    rectifier,
                    "_write",
                    side_effect=OSError("disk full"),
                ),
                redirect_stdout(io.StringIO()),
            ):
                result = rectifier.main(["rectify-all"])

            self.assertEqual(result, 1)


class UsageTrackingTests(unittest.TestCase):
    def test_tracker_aggregates_cost_and_tokens_per_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "usage.sqlite3"
            with mock.patch.object(usage_tracker, "DATABASE_PATH", database_path):
                usage_tracker.record_usage("groq/openai/gpt-oss-120b", 100, 25, 0.001)
                usage_tracker.record_usage("groq/openai/gpt-oss-120b", 50, 5, None)
                usage_tracker.record_usage("other/test", 999, 999, 1.0)
                summary = usage_tracker.get_usage_summary(
                    "groq/openai/gpt-oss-120b"
                )

        self.assertEqual(summary["calls"], 2)
        self.assertEqual(summary["prompt_tokens"], 150)
        self.assertEqual(summary["completion_tokens"], 30)
        self.assertAlmostEqual(summary["estimated_cost_usd"], 0.001)
        self.assertEqual(summary["unpriced_calls"], 1)

    def test_successful_response_usage_is_recorded(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "usage.sqlite3"
            with (
                mock.patch.object(usage_tracker, "DATABASE_PATH", database_path),
                mock.patch.object(
                    rectification_system,
                    "LLM_MODEL_NAME",
                    "groq/openai/gpt-oss-120b",
                ),
            ):
                rectification_system._record_response_usage(response)
                summary = usage_tracker.get_usage_summary(
                    "groq/openai/gpt-oss-120b"
                )

        self.assertEqual(summary["calls"], 1)
        self.assertEqual(summary["prompt_tokens"], 100)
        self.assertEqual(summary["completion_tokens"], 40)
        self.assertGreater(summary["estimated_cost_usd"], 0)

    def test_usage_is_recorded_when_model_pricing_is_unmapped(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "usage.sqlite3"
            with (
                mock.patch.object(usage_tracker, "DATABASE_PATH", database_path),
                mock.patch.object(
                    rectification_system,
                    "LLM_MODEL_NAME",
                    "openai/gpt-oss-120b",
                ),
                mock.patch.object(
                    rectification_system,
                    "estimate_cost_usd",
                    side_effect=rectification_system.ModelNotMappedError(
                        "Pricing metadata is missing"
                    ),
                ),
            ):
                rectification_system._record_response_usage(response)
                summary = usage_tracker.get_usage_summary("openai/gpt-oss-120b")

        self.assertEqual(summary["calls"], 1)
        self.assertEqual(summary["prompt_tokens"], 10)
        self.assertEqual(summary["completion_tokens"], 3)
        self.assertIsNone(summary["estimated_cost_usd"])
        self.assertEqual(summary["unpriced_calls"], 1)

    def test_budget_checker_displays_local_provider_usage(self):
        with (
            mock.patch.object(budget_checker, "LLM_API_KEY", "test-key"),
            mock.patch.object(
                budget_checker,
                "LLM_API_BASE",
                "https://api.groq.com/openai/v1",
            ),
            mock.patch.object(
                budget_checker, "MODEL_NAME", "groq/openai/gpt-oss-120b"
            ),
            mock.patch.object(
                budget_checker,
                "get_usage_summary",
                return_value={
                    "calls": 3,
                    "prompt_tokens": 400,
                    "completion_tokens": 50,
                    "estimated_cost_usd": 0.002,
                    "unpriced_calls": 0,
                },
            ),
            mock.patch.object(sys, "argv", ["budget_checker.py"]),
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(budget_checker.main(), 0)

        self.assertIn("LLM API Usage (local estimate)", output.getvalue())
        self.assertIn("0.002000", output.getvalue())
        self.assertIn("groq/openai/gpt-oss-120b", output.getvalue())

    def test_budget_checker_uses_proxy_for_account_budget(self):
        with (
            mock.patch.object(budget_checker, "LLM_API_KEY", "test-key"),
            mock.patch.object(
                budget_checker,
                "LLM_API_BASE",
                "https://recllm.brahmastra.tech/",
            ),
            mock.patch.object(
                budget_checker,
                "get_key_info",
                return_value={
                    "info": {
                        "spend": 1.25,
                        "max_budget": 3.0,
                    }
                },
            ) as get_key_info,
            mock.patch.object(sys, "argv", ["budget_checker.py"]),
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(budget_checker.main(), 0)

        get_key_info.assert_called_once_with(
            "test-key",
            "https://recllm.brahmastra.tech/",
        )
        self.assertIn("Remaining: $1.7500", output.getvalue())

    def test_budget_checker_reports_zero_before_any_tracked_calls(self):
        with (
            mock.patch.object(budget_checker, "LLM_API_KEY", "test-key"),
            mock.patch.object(budget_checker, "LLM_API_BASE", "https://direct.api"),
            mock.patch.object(
                budget_checker, "MODEL_NAME", "groq/openai/gpt-oss-120b"
            ),
            mock.patch.object(
                budget_checker,
                "get_usage_summary",
                return_value={
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "estimated_cost_usd": None,
                    "unpriced_calls": 0,
                },
            ),
            mock.patch.object(sys, "argv", ["budget_checker.py"]),
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(budget_checker.main(), 0)

        self.assertIn("$0.000000 (no calls tracked yet)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
