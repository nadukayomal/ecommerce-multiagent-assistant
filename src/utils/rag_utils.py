import re
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List

from loguru import logger

from src.utils.config_utils import get_rag_config

FAQ_QUESTION_PATTERN = re.compile(r"^\s*\*\*Q:\s*(.*?)\*\*\s*$")
FAQ_ANSWER_PATTERN = re.compile(r"^\s*A:\s*(.*)$")


def load_faqs() -> List[Dict[str, str]]:
	"""Load explicit question-and-answer pairs from configured FAQ Markdown files.

	Args:
		None.

	Returns:
		A list of dictionaries with ``query`` and ``answer`` string values.
	"""
	faq_directory = Path(get_rag_config()["data"]["faq"])
	if not faq_directory.is_absolute():
		faq_directory = Path(__file__).resolve().parents[2] / faq_directory

	faq_files = sorted(faq_directory.glob("*.md"))
	if not faq_files:
		logger.warning("No FAQ Markdown files found in {}", faq_directory)
		return []

	faqs: List[Dict[str, str]] = []
	for faq_file in faq_files:
		try:
			lines = faq_file.read_text(encoding="utf-8").splitlines()
		except OSError as exc:
			logger.error("Could not read FAQ file {}: {}", faq_file, exc)
			raise

		index = 0
		while index < len(lines):
			question_match = FAQ_QUESTION_PATTERN.match(lines[index])
			if question_match is None:
				index += 1
				continue

			query = question_match.group(1).strip()
			answer_lines: List[str] = []
			answer_started = False
			next_index = index + 1

			# Collect the answer until the next marked question. Markdown
			# headings are section labels, not part of the preceding answer.
			while next_index < len(lines):
				line = lines[next_index]
				if FAQ_QUESTION_PATTERN.match(line):
					break

				answer_match = FAQ_ANSWER_PATTERN.match(line)
				if answer_match is not None:
					answer_started = True
					answer_lines.append(answer_match.group(1).strip())
				elif answer_started and not line.lstrip().startswith("#"):
					answer_lines.append(line.strip())

				next_index += 1

			answer = "\n".join(line for line in answer_lines if line).strip()
			if query and answer:
				faqs.append({"query": query, "answer": answer})
			else:
				logger.warning(
					"Skipping FAQ entry without both a question and answer in {}",
					faq_file,
				)

			# Revisit the next question on the following loop iteration.
			index = next_index

	return faqs


def format_docs(docs):
	"""Join document contents into one readable string.

	Args:
		docs: An iterable of documents with page_content or content fields.

	Returns:
		A string containing the non-empty document contents.
	"""
	contents = []
	for doc in docs or []:
		if isinstance(doc, Mapping):
			content = doc.get("page_content", doc.get("content", ""))
		else:
			content = getattr(doc, "page_content", getattr(doc, "content", ""))
		if content:
			contents.append(str(content).strip())
	return "\n\n".join(content for content in contents if content)


def calculate_confidence(docs, query):
	"""Estimate retrieval confidence from document scores or query overlap.

	Args:
		docs: Retrieved documents, optionally containing similarity scores.
		query: The search query used to retrieve the documents.

	Returns:
		A confidence value between 0.0 and 1.0.
	"""
	docs = list(docs or [])
	if not docs:
		return 0.0

	scores = []
	for doc in docs:
		metadata = doc.get("metadata", {}) if isinstance(doc, Mapping) else getattr(doc, "metadata", {})
		metadata = metadata if isinstance(metadata, Mapping) else {}
		score = next((metadata[key] for key in ("relevance_score", "similarity", "score") if key in metadata), None)
		if score is not None:
			try:
				score = float(score)
				if 0.0 <= score <= 1.0:
					scores.append(score)
				elif score < 0.0:
					scores.append(1.0 / (1.0 + abs(score)))
				else:
					scores.append(score / (1.0 + score))
				continue
			except (TypeError, ValueError):
				pass

		distance = metadata.get("distance")
		if distance is not None:
			try:
				scores.append(1.0 / (1.0 + max(0.0, float(distance))))
				continue
			except (TypeError, ValueError):
				pass

		content = doc.get("page_content", doc.get("content", "")) if isinstance(doc, Mapping) else getattr(doc, "page_content", getattr(doc, "content", ""))
		query_terms = set(re.findall(r"\w+", str(query).lower()))
		content_terms = set(re.findall(r"\w+", str(content).lower()))
		scores.append(len(query_terms & content_terms) / len(query_terms) if query_terms else 0.0)

	return sum(scores) / len(scores)


def extract_citation(text):
	"""Find bracketed citation markers in text.

	Args:
		text: Text that may contain citations such as [1] or [Source: ...].

	Returns:
		A list of unique citation markers in their order of appearance.
	"""
	citations = re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*|(?:Source|引用):[^\]]+)\]", str(text or ""), re.IGNORECASE)
	return list(dict.fromkeys(citation.strip() for citation in citations))


def truncate_text(text, max_length):
	"""Limit text to a maximum number of characters.

	Args:
		text: Text to truncate.
		max_length: Maximum number of characters to return.

	Returns:
		The original text if short enough, otherwise a truncated string.
	"""
	text = str(text or "")
	max_length = max(0, int(max_length))
	return text if len(text) <= max_length else text[:max_length]
