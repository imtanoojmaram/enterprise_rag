# Why are we doing this?
# Because later stages need two different kinds of information:
# - Metadata tells us which documents a user can access, which version applies, quality scores, dates, etc.
# - Parsed content provides the actual text, sections, tables and hierarchy for chunking and retrieval.
# Combining them into one logical document record gives downstream processing a consistent input.


import json, os
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
import re
from pathlib import Path

def txt_to_md(raw_content):
    lines = raw_content.splitlines()
    md_lines = []

    for line in lines:

        # Match top-level sections like "1. Scope of Services" -> "## 1. Scope of Services"
        if re.match(r"^\d+\.\s+[A-Z]", line):
            md_lines.append(f"## {line}")
            
        # Match sub-clauses like "2.1 Initial Term: Body..." -> "### 2.1 Initial Term\nBody..."
        elif match := re.match(r"^(\d+\.\d+\s+[^:]+):\s*(.*)", line):
            heading, body = match.groups()
            md_lines.append(f"### {heading}\n{body}")
        else:
            md_lines.append(line)

    return "\n".join(md_lines)

# Initializations
documents_list = os.listdir("sample_dataset/documents")
combined_parsed_data = {}
converter = DocumentConverter()
parsed_data_output_filepath = "outputs/parsed"


# a mapping for each doc_id to its corresponding filename
doc_id_to_filename = {}
for file in documents_list:
    doc_id = file.split('_')[0]
    doc_id_to_filename[doc_id] = file
# need to add a fileaccess checkup for all files before proceeding

# loading json file
with open("sample_dataset/triage_metadata.json", "r") as metadata_file:
    metadata_content = json.load(metadata_file)


# fetch the matching document using doc_id
for item in metadata_content:
    combined_parsed_data["metadata"] = item

    doc_id = item["doc_id"]
    filename = doc_id_to_filename[doc_id]

    # check the file type and parse using docling. then convert to json
    if filename.endswith(".txt"):
        doc_path = Path(f"sample_dataset/documents/{filename}")
        raw_content = doc_path.read_text(encoding = "utf8")

        conv_lines = txt_to_md(raw_content)

        # The line format=InputFormat.MD tells Docling to treat your raw string specifically as Markdown
        # Under the hood, convert_string() is simply a convenience wrapper that encodes your string into a DocumentStream 
        parsed_data = converter.convert_string(content = conv_lines, format = InputFormat.MD).document
        combined_parsed_data["parsed_data"] = parsed_data.export_to_dict()

        # saving output to a json file
        with open(f"{parsed_data_output_filepath}/{doc_id}.json", "w") as file:
            json.dump(combined_parsed_data, file, indent = 2)


    elif filename.endswith(".md"):
        doc_path = Path(f"sample_dataset/documents/{filename}")        
        parsed_data = converter.convert(doc_path).document
        combined_parsed_data["parsed_data"] = parsed_data.export_to_dict()

        # saving output to a json file
        with open(f"{parsed_data_output_filepath}/{doc_id}.json", "w") as file:
                    json.dump(combined_parsed_data, file, indent = 2)

    else:
        print("No file found for the corersponding metadata doc_id ")

