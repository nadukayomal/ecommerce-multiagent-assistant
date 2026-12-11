import re
from collections.abc import Mapping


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
