
import streamlit as st
from utils.document_processor import extract_document
from detector import analyze_text


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Assignment & PPT Detector",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# 2. HELPER FUNCTION FOR DOCUMENT SECTIONS
# ==========================================


def get_section_details(section, index):

    if isinstance(section, dict):

        title = (
            section.get("title")
            or section.get("section")
            or section.get("page")
            or section.get("slide")
            or f"Section {index}"
        )

        content = section.get("text", "")

        return str(title), str(content)

    elif isinstance(section, str):

        return f"Section {index}", section

    return f"Section {index}", str(section)



# ==========================================
# 3. HEADER
# ==========================================

st.title("AI Assignment & PPT Detector")

st.write(
    "An experimental machine-learning application "
    "for analysing writing patterns in academic documents."
)

st.info(
    "This application provides experimental AI-associated "
    "and human-associated writing indicators. "
    "It cannot prove who wrote a document."
)

st.divider()


# ==========================================
# 4. DOCUMENT UPLOAD
# ==========================================

st.header("1. Upload Your Document")

uploaded_file = st.file_uploader(
    "Choose a document to analyse",
    type=["pdf", "pptx", "docx", "txt"]
)


if uploaded_file is not None:

    st.success(
        f"Selected file: {uploaded_file.name}"
    )

    analyse_button = st.button(
        "Extract and Analyse Document",
        type="primary"
    )

    if analyse_button:

        try:

            # ==================================
            # 5. DOCUMENT EXTRACTION
            # ==================================

            with st.spinner(
                "Extracting document content..."
            ):

                document = extract_document(uploaded_file)

            st.success(
                "Document extraction completed successfully!"
            )

            full_text = document.get("full_text", "")

            if not full_text.strip():

                st.warning(
                    "No readable text was extracted. "
                    "The document may contain scanned pages "
                    "or images requiring OCR."
                )

            else:

                # ==================================
                # 6. DOCUMENT INFORMATION
                # ==================================

                st.header("2. Document Information")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "File Type",
                    document.get("file_type", "Unknown")
                )

                col2.metric(
                    "Total Words",
                    document.get(
                        "total_words",
                        len(full_text.split())
                    )
                )

                col3.metric(
                    "Total Sections",
                    document.get(
                        "total_sections",
                        len(document.get("sections", []))
                    )
                )

                # ==================================
                # 7. AI DETECTION
                # ==================================

                st.header("3. AI Pattern Analysis")

                with st.spinner(
                    "Analysing document writing patterns..."
                ):

                    result = analyze_text(full_text)

                if result["status"] == "insufficient_text":

                    st.warning(result["message"])

                elif result["status"] == "success":

                    st.subheader("Analysis Results")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "AI-associated score",
                        f'{result["ai_score"]}%'
                    )

                    col2.metric(
                        "Human-associated score",
                        f'{result["human_score"]}%'
                    )

                    st.write("AI-associated model score")

                    st.progress(
                        min(
                            max(
                                int(result["ai_score"]),
                                0
                            ),
                            100
                        )
                    )

                    st.write(
                        "**Model classification:**",
                        result["result"]
                    )

                    st.warning(
                        result.get(
                            "notice",
                            "Experimental model estimate only."
                        )
                    )

                else:

                    st.warning(
                        "The detector returned an unexpected result."
                    )

                # ==================================
                # 8. EXTRACTED DOCUMENT CONTENT
                # ==================================

                st.header("4. Extracted Document Content")

                with st.expander(
                    "View Complete Extracted Text"
                ):

                    st.text_area(
                        "Document Text",
                        value=full_text,
                        height=350,
                        disabled=True
                    )

                # ==================================
                # 9. DOWNLOAD EXTRACTED TEXT
                # ==================================

                st.download_button(
                    label="Download Extracted Text",
                    data=full_text,
                    file_name="extracted_document.txt",
                    mime="text/plain"
                )

                # ==================================
                # 10. DOCUMENT SECTIONS
                # ==================================

                st.header("5. Document Sections")

                sections = document.get("sections", [])

                if sections:

                    for index, section in enumerate(
                        sections,
                        start=1
                    ):

                        section_title, section_text = (
                            get_section_details(
                                section,
                                index
                            )
                        )

                        with st.expander(section_title):

                            if section_text.strip():

                                st.write(section_text)

                            else:

                                st.caption(
                                    "No readable text in this section."
                                )

                else:

                    st.info(
                        "No individual document sections were returned."
                    )

        # ======================================
        # 11. ERROR HANDLING
        # ======================================

        except FileNotFoundError as e:

            st.error(
                f"Required file not found: {str(e)}"
            )

        except ValueError as e:

            st.error(
                f"Document or analysis error: {str(e)}"
            )

        except Exception as e:

            st.error(
                f"Something went wrong: {str(e)}"
            )

            st.caption(
                "Check the VS Code terminal for additional error details."
            )


else:

    st.info(
        "Upload a PDF, PPTX, DOCX or TXT file "
        "to begin your analysis."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI Assignment & PPT Detector | Experimental Academic Project"
)

st.caption(
    "Results are model estimates, not proof of AI authorship. "
    "Human review is necessary."
)

