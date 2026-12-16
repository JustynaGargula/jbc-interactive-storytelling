import streamlit as st
from datetime import datetime
from utils.general import get_or_create_session_id, get_spreadsheet_with_auth

keys = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15", "q16", "q17", "q18", "q19", "q20", "m1", "m2"]
options_scale = ["1", "2", "3", "4", "5"]

def display_all_questions():
    with st.sidebar:
        global page_text_part
        page_text_part = st.session_state["page_text"].get("evaluation_module", {})
        scale_descriptions = page_text_part.get("scale_descriptions", "")
        job_options = page_text_part.get("demographics", {}).get("job_options", [])

        st.header(page_text_part.get("header"))
        st.write(f"{page_text_part.get('description')}\n{scale_descriptions}.")

        # Wyszukiwanie i filtrowanie treści [zwykłe filtry]
        st.subheader(page_text_part.get("search_and_filtering", {}).get("subheader"))
        st.pills(label=page_text_part.get("search_and_filtering", {}).get("filter_choice_label"), options=options_scale, selection_mode="single", key=keys[0])
        st.pills(label=page_text_part.get("search_and_filtering", {}).get("subject_list_readability_label"), options=options_scale, selection_mode="single", key=keys[1])
        st.pills(label=page_text_part.get("search_and_filtering", {}).get("multi_subject_addition_label"), options=options_scale, selection_mode="single", key=keys[2])
        st.pills(label=page_text_part.get("search_and_filtering", {}).get("search_intuitiveness_label"), options=options_scale, selection_mode="single", key=keys[3])
        st.pills(label=page_text_part.get("search_and_filtering", {}).get("usefullness_label"), options=options_scale, selection_mode="single", key=keys[4])

        # Wyszukiwanie treści [zapytanie tekstowe]
        st.subheader(page_text_part.get("textual_search", {}).get("subheader"))
        st.pills(label=page_text_part.get("textual_search", {}).get("query_clarity_label"), options=options_scale, selection_mode="single", key=keys[5])
        st.pills(label=page_text_part.get("textual_search", {}).get("query_effectiveness_label"), options=options_scale, selection_mode="single", key=keys[6])

        # Wybór narracji
        st.subheader(page_text_part.get("narrative_selection", {}).get("subheader"))
        st.pills(label=page_text_part.get("narrative_selection", {}).get("narration_type_intuitiveness_label"), options=options_scale, selection_mode="single", key=keys[7])

        # Dodatkowe opcje filtrowania
        st.subheader(page_text_part.get("additional_filter_options", {}).get("subheader"))
        st.pills(label=page_text_part.get("additional_filter_options", {}).get("related_documents_option_label"), options=options_scale, selection_mode="single", key=keys[8])

        # Oś czasu
        st.subheader(page_text_part.get("timeline", {}).get("subheader"))
        st.pills(label=page_text_part.get("timeline", {}).get("timeline_understanding_label"), options=options_scale, selection_mode="single", key=keys[9])
        st.pills(label=page_text_part.get("timeline", {}).get("timeline_visual_readability_label"), options=options_scale, selection_mode="single", key=keys[10])
        st.pills(label=page_text_part.get("timeline", {}).get("timeline_document_discovery_label"), options=options_scale, selection_mode="single", key=keys[11])
        st.pills(label=page_text_part.get("timeline", {}).get("timeline_document_navigation_label"), options=options_scale, selection_mode="single", key=keys[12])

        # Narracja historyczna
        st.subheader(page_text_part.get("historical_narrative", {}).get("subheader"))
        st.pills(label=page_text_part.get("historical_narrative", {}).get("historical_story_quality_label"), options=options_scale, selection_mode="single", key=keys[13])
        st.pills(label=page_text_part.get("historical_narrative", {}).get("historical_summary_quality_label"), options=options_scale, selection_mode="single", key=keys[14])

        # Narracja interaktywna
        st.subheader(page_text_part.get("interactive_narrative", {}).get("subheader"))
        st.pills(label=page_text_part.get("interactive_narrative", {}).get("interactive_path_intuitiveness_label"), options=options_scale, selection_mode="single", key=keys[15])
        st.pills(label=page_text_part.get("interactive_narrative", {}).get("interactive_choice_impact_label"), options=options_scale, selection_mode="single", key=keys[16])
        st.pills(label=page_text_part.get("interactive_narrative", {}).get("interactive_choices_satisfaction_label"), options=options_scale, selection_mode="single", key=keys[17])

        # Ogólne wrażenia z aplikacji
        st.subheader(page_text_part.get("overall_app_experience", {}).get("subheader"))
        st.pills(label=page_text_part.get("overall_app_experience", {}).get("overall_app_rating_label"), options=options_scale, selection_mode="single", key=keys[18])
        st.pills(label=page_text_part.get("overall_app_experience", {}).get("tooltip_label"), options=options_scale, selection_mode="single", key=keys[19])
        st.text_area(label=page_text_part.get("optional_feedback", {}).get("label"), key="q_opt", placeholder=page_text_part.get("optional_feedback", {}).get("placeholder"))

        # Metryczka
        st.subheader(page_text_part.get("demographics", {}).get("subheader"))
        st.radio(label=page_text_part.get("demographics", {}).get("radio_label"), options=job_options, key=keys[20], index=None)
        st.text_input(label=page_text_part.get("demographics", {}).get("text_input_label"), key=keys[21], value=None)
        st.caption(page_text_part.get("demographics", {}).get("caption"))

        st.space("xsmall")

        questions_answered_percentage_float = check_number_of_answered_questions() / len(keys)
        st.progress(questions_answered_percentage_float, f"{check_number_of_answered_questions()} / {len(keys)} {page_text_part.get('questions_answered')}")

        if st.button(page_text_part.get("buttons", {}).get("submit")):
            save_evaluation()

def check_number_of_answered_questions():
    counter = 0
    for key in keys:
        if st.session_state[key] != None:
            counter += 1
    return counter


def save_evaluation() -> None:
    """
    Collects user answers, appends timestamp and session ID,
    and saves the complete record as a new row in Google Sheets.
    """
    # Fetch answers based on predefined keys
    answers = [st.session_state.get(k) for k in keys]

    if any(a is None for a in answers):
        st.warning(page_text_part.get("messages", {}).get("warning_incomplete"))
        return

    # Handle the optional comment
    optional_answer = st.session_state.get("q_opt") or page_text_part.get("messages", {}).get("optional_answer_default")

    # Insert optional answer before the last two demographic questions
    answers = answers[0:-2] + [optional_answer] + answers[-2:]

    # Get session ID and current timestamp
    session_id = get_or_create_session_id()
    current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Authorize and connect to Google Sheets
    sheet = get_spreadsheet_with_auth("spreadsheet")

    # Construct the data row.
    # Index 0: Timestamp (Column A)
    # Index 1: Session ID (Column B)
    # Index 2+: Survey answers (Columns C onwards)
    row = [current_timestamp, session_id] + answers

    # Append to the Google Sheet
    sheet.append_row(row)

    st.success(page_text_part.get("messages", {}).get("success_thank_you"))

def display_feedback_form():
    """ Displays a feedback form for users to submit their feedback.
        :return: Tuple containing rating, type, comment, and submit_button values.
    """
    with st.form(key="feedback_form", clear_on_submit=True):
        st.subheader("Wyślij nam informację zwrotną")
        st.caption("Jak oceniasz aplikację?", help="Możesz ocenić aplikację klikając na jedną z twarzy poniżej. Twarz po lewej stronie oznacza najniższą ocenę, a twarz po prawej stronie oznacza najwyższą ocenę.")
        rating = st.feedback("faces")
        type = st.selectbox("Wybierz typ odpowiedzi", ["Opis wrażeń", "Zgłoszenie problemu", "Sugestia ulepszenia", "Mieszana", "Inne"], filter_mode=None)
        comment = st.text_area("Tu możesz opisać swoje wrażenia, zgłosić problemy itd.")
        submit_button = st.form_submit_button("Wyślij")
    return rating, type, comment, submit_button

def handle_feedback_submission(rating: int, type: str, comment: str, submit_button: bool):
    """ Handles the submission of feedback form data to Google Sheets.
        :param rating: User's rating of the application.
        :param type: Type of feedback provided by the user.
        :param comment: User's comment about the application.
        :param submit_button: The submit button for the feedback form.
    """

    if submit_button:
        try:
            session_id = get_or_create_session_id()
            current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            sheet = get_spreadsheet_with_auth("feedback_spreadsheet")

            row = [session_id, current_date, rating+1, type, comment]
            sheet.append_row(row)

        except Exception as e:
            print(f"Error while submitting feedback: {e}")
            st.error("Wystąpił błąd podczas przesyłania opinii. Proszę spróbować ponownie.")
        else:
            st.success("Dziękujemy za przesłanie opinii!")