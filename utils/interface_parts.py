import json

import streamlit as st

from .general import read_names_from_file, translate_names_to_english, translate_names_to_polish
from .filtering_data import display_and_collect_subject_filters

def display_result_type_options(page_text_part: str, is_advanced_mode_on: bool):
    medium_length = 1200
    output_type = st.segmented_control(
        page_text_part.get("output_type_label"),
        page_text_part.get("output_type_options"),
        selection_mode="single", default=page_text_part.get("timeline"), required=True, width=medium_length)

    if output_type == page_text_part.get("interactive_story") and is_advanced_mode_on:
        col1, col2 = st.columns(2, vertical_alignment="center", width=int(1/2*medium_length))
        with col1:
            story_depth = st.number_input(page_text_part.get("story_depth_label"), min_value=1, max_value=5, value=3, step=1, help=page_text_part.get("story_depth_help_text"))
        with col2:
            choices_per_chapter = st.number_input(page_text_part.get("choices_per_chapter_label"), min_value=2, max_value=4, value=2, step=1, help=page_text_part.get("choices_per_chapter_help_text"))
    else:
        story_depth = None
        choices_per_chapter = None

    st.space("small")

    return output_type, story_depth, choices_per_chapter

def display_filters_choice(page_text_part):
    filters_choice = st.segmented_control(
        page_text_part.get("filters_choice_label"),
        options=page_text_part.get("filters_choice_options"),
        selection_mode="single", default=page_text_part.get("default_filters_choice"),
        width="stretch")
    st.space("xsmall")
    return filters_choice

def display_subjects_choice(page_text_part, is_advanced_mode_on):
    if st.session_state.get("language") == "pl":
        categorized_subject_names = read_names_from_file("grouped_subjects", "pl")
        selected_subject_names = display_and_collect_subject_filters(page_text_part, categorized_subject_names)
    elif st.session_state.get("language") == "en":
        all_english_subject_names = read_names_from_file("subjects", "en")
        all_polish_subject_names = read_names_from_file("subjects", "pl")
        categorized_subject_names = read_names_from_file("grouped_subjects", "en")

        english_selected_subject_names = display_and_collect_subject_filters(page_text_part, categorized_subject_names)
        st.write("*Notes: The subjects in English were translated by AI and may not be entirely accurate. The subjects in the generated story will be based on the Polish names, but you can select them using their English translations.*")

        selected_subject_names = translate_names_to_polish(english_selected_subject_names, all_english_subject_names, all_polish_subject_names)

    general_fit_type_names = ["or", "and"]
    if is_advanced_mode_on:
        fit_type = st.radio(page_text_part.get("fit_type_label"), page_text_part.get("fit_type_options"), horizontal=True, help=page_text_part.get("fit_type_help_text"))
        fit_type = general_fit_type_names[page_text_part.get("fit_type_options").index(fit_type)]
    else:
        fit_type = general_fit_type_names[0]

    st.space("xxsmall")

    return selected_subject_names, fit_type

def display_date_range_choice(page_text_part, dates_range):
    selected_date_range = st.slider(
        label = page_text_part.get("date_range_filter_label"),
        min_value=dates_range[0],
        max_value=dates_range[1],
        value=dates_range,
        help=page_text_part.get("date_range_help_text")
    )
    st.space("xxsmall")
    return selected_date_range

def display_text_query(page_text_part):
    st.subheader(page_text_part.get("query_filter_header"))
    user_query = st.text_area(page_text_part.get("query_filter_label"), height=200, placeholder=page_text_part.get("query_filter_placeholder"))
    st.space("xxsmall")
    return user_query

def display_additional_documents_checkbox(page_text_part, is_advanced_mode_on):
    max_docs_number = 10
    if is_advanced_mode_on:
        with st.container(border=None, horizontal=True, vertical_alignment="center"):
            selected_related = st.checkbox(page_text_part.get("related_documents_label"),
                help=page_text_part.get("related_documents_help_text"))
            max_docs_number = st.number_input(page_text_part.get("max_related_documents_label"), min_value=1, max_value=100, value=10, step=1, help=page_text_part.get("max_related_documents_help_text"), width=150)
        st.space("xxsmall")
    else:
        selected_related = False
    return selected_related, max_docs_number

def display_recommended_subjects(page_text_part):
    selected_subject_names, selected_date_range = [], []
    fit_type, user_query = None, None
    page_language = st.session_state.get("language")

    with open("data/recommended_subjects.json", "r", encoding="utf-8") as file:
        recommended_subjects = json.load(file)

    subject_names_with_ids = {}
    for subject_key, subject_values in recommended_subjects.items():
        subject_names_with_ids[subject_key] = subject_values.get(f"name_{page_language}", "")

    st.subheader(page_text_part.get("recommended_subjects_label"))
    selected_subject = st.pills(label=page_text_part.get("recommended_subjects_label"), options=list(subject_names_with_ids.values()), selection_mode="single", required=True, help=page_text_part.get("recommended_subjects_help_text"), width="stretch", label_visibility="hidden")
    cols = st.columns(len(subject_names_with_ids), wrap=False, gap=None)
    for col, subject_id in zip(cols, subject_names_with_ids.keys()):
        tooltip = create_recommended_subject_tooltip(recommended_subjects.get(subject_id), page_text_part, page_language)
        with col:
            with st.popover("❔"):
                st.write(tooltip)

    st.space("small")

    selected_subject_id = ""
    for id, name in subject_names_with_ids.items():
        if name ==selected_subject:
            selected_subject_id = id

    selected_subject_names = recommended_subjects.get(selected_subject_id, {}).get("subject_names", [])
    selected_date_range = tuple(recommended_subjects.get(selected_subject_id, {}).get("date_range", []))
    fit_type = recommended_subjects.get(selected_subject_id, {}).get("fit_type", None)
    user_query = recommended_subjects.get(selected_subject_id, {}).get(f"user_query_{page_language}", None)

    return selected_subject_names, selected_date_range, fit_type, user_query

def create_recommended_subject_tooltip(subject_info: dict, page_text_part: dict, page_language: str)->str:
    tooltip = ""
    tooltip += f"{page_text_part.get('recommended_subjects_part_1')}:\n"
    subject_names = subject_info.get("subject_names")
    if page_language == "en":
        subject_names = translate_names_to_english(subject_names, read_names_from_file("subjects", "en"), read_names_from_file("subjects", "pl"))
    for subject in subject_names:
        tooltip += f"- {subject}\n"
    dates=subject_info.get("date_range")
    tooltip += f"\n{page_text_part.get('recommended_subjects_part_2')}: {dates[0]}-{dates[1]}\n\n"
    tooltip += f"{page_text_part.get('recommended_subjects_part_3')}: "
    tooltip += f"*{subject_info.get(f'user_query_{page_language}')}*"
    return tooltip
