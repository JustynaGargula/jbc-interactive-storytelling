import glob
import json
from pathlib import Path
from typing import List
import streamlit as st
from evaluation_module import display_feedback_form, handle_feedback_submission
from models import Document, KnowledgeGraph, Relation, Subject
from .downloading_data_and_creating_graph import build_kg_from_rdf, create_graph, export_kg_to_jsonld, get_ids, get_rdfs, save_jsonld_to_file, save_rdfs_to_file
from .filtering_data import get_data_based_on_selected_filters, get_data_based_on_text_query
from .general import convert_data_to_dataframe, convert_dataframe_to_data, show_button_status
from .interactive_story import display_interactive_story, generate_interactive_story_from_data
from .historical_story import display_historical_story, generate_historical_story_from_data
from .timeline import display_timeline, generate_timeline, generate_timeline_description
from .interface_parts import display_additional_documents_checkbox, display_date_range_choice, display_filters_choice, display_recommended_subjects, display_result_type_options, display_text_query, display_subjects_choice

@st.cache_data(show_spinner=False)
def import_knowledge_graph_from_jsonld_file(jsonld_file: str) -> KnowledgeGraph:
    """
    Importuje graf wiedzy z pliku JSON-LD.

    :param jsonld_file: ścieżka do pliku JSON-LD zawierającego graf wiedzy
    :type jsonld_file: str
    :return kg: zaimportowany graf wiedzy
    :rtype: KnowledgeGraph
    """
    with open(jsonld_file, "r", encoding="utf-8") as f:
        jsonld_graph = json.load(f)

    kg = KnowledgeGraph()

    for item in jsonld_graph.get("@graph", []):
        if "Document" in item.get("@type", []):
            # print(f"Importuję dokument: {item.get('title')} (ID: {item.get('@id')})")
            doc = Document(
                identifier=item.get("@id"),
                title=item.get("title"),
                description=item.get("description", ""),
                subjects=item.get("subject", []),
                date_raw=item.get("date", ""),
                creator=item.get("creator", ""),
                publisher=item.get("publisher", ""),
                type=item.get("type", ""),
            )
            kg.add_document(doc) # to doda inne pola związane z datą

        elif "Subject" in item.get("@type", []):
            subject_id = item.get("@id").split("/")[-1]
            kg.subjects[subject_id] = Subject(
                name=item.get("name"),
                documents=item.get("documents", [])
            )

        elif "Relation" in item.get("@type", []):
            kg.relations.append(Relation(
                source_id=item.get("sourceId"),
                target_id=item.get("targetId"),
                relation_type=item.get("relationType"),
                weight=item.get("weight", 1.0)
            ))

    print(f"Zaimportowano graf wiedzy z {jsonld_file}, wczytano {len(kg.documents)} dokumentów, {len(kg.subjects)} tematów i {len(kg.relations)} relacji.")
    return kg

@st.cache_data(show_spinner=False)
def get_knowledge_graph_from_ris(ris_files_directory_path: str,  rdfs_directory_path: str, allowed_centuries: List[int], jsonld_output_file: str, already_downloaded_rdfs: bool = False, want_to_save_jsonld: bool = True) -> KnowledgeGraph:
    """
    Tworzy graf wiedzy na podstawie pliku RIS i folderu z rdfami.

    :param ris_files_directory_path: Ścieżka do folderu z plikami RIS
    :type ris_files_directory_path: str
    :param rdfs_directory_path: Ścieżka do folderu z plikami RDF
    :type rdfs_directory_path: str
    :param jsonld_output_file: Ścieżka do pliku wyjściowego JSON-LD
    :type jsonld_output_file: str
    :param already_downloaded_rdfs: Czy pliki RDF zostały już pobrane
    :type already_downloaded_rdfs: bool
    :param already_saved_jsonld: Czy graf JSON-LD został już zapisany
    :type already_saved_jsonld: bool
    :return: Graf wiedzy
    :rtype: KnowledgeGraph
    """

    files = []
    for file in glob.glob(f"{ris_files_directory_path}" + "/*.ris"):
        files.append(file)
    ids = get_ids(files)
    rdfs_path = Path(rdfs_directory_path)

    if not already_downloaded_rdfs or not (rdfs_path.exists() and rdfs_path.is_dir() and any(rdfs_path.iterdir())):
        rdfs = get_rdfs(ids)
        save_rdfs_to_file(rdfs, ids, rdfs_directory_path)

    g = create_graph(rdfs_directory_path)
    # utils.save_data_to_one_file(g, "turtle", ".ttl")

    kg = build_kg_from_rdf(g, allowed_centuries)
    print(f"Wczytano {len(kg.documents)} dokumentów do grafu wiedzy.")

    if want_to_save_jsonld:
        jsonld_graph = export_kg_to_jsonld(kg)
        save_jsonld_to_file(jsonld_graph, jsonld_output_file)

    return kg

def display_interface_top_part():
    """
    Wyświetla górną część interfejsu użytkownika (tytuł i opis) w aplikacji Streamlit.
    """
    page_text_part = st.session_state["page_text"].get("utils_display_interface_top_part")
    st.title(page_text_part.get("main_header"))
    st.write(page_text_part.get("main_description"))
    st.space("small")


def display_interface_main_part(dates_range: tuple, kg: KnowledgeGraph):
    """
    Wyświetla główną część interfejsu użytkownika w aplikacji Streamlit, umożliwiając wybór filtrów i generowanie opowieści lub osi czasu.

    :param dates__range: Zakres lat (np. (1800, 1900))
    :type dates__range: tuple
    :param kg: Graf wiedzy
    :type kg: KnowledgeGraph
    """
    page_text_part = st.session_state["page_text"].get("utils_display_interface_main_part")

    output_type, story_depth, choices_per_chapter, filters_choice, selected_subject_names, fit_type, selected_date_range, selected_related, max_docs_number, generate_button, user_query = display_whole_filters_sections(page_text_part, dates_range)

    story_placeholder = st.empty()
    is_output = False
    df = None
    if "second_generate" not in st.session_state:
        st.session_state["second_generate"] = False
    if "other_output_type" not in st.session_state:
        st.session_state["other_output_type"] = None
    if "df" not in st.session_state:
        st.session_state["df"] = None
    if "timeline_fig" not in st.session_state:
        st.session_state["timeline_fig"] = None
    if "timeline_description" not in st.session_state:
        st.session_state["timeline_description"] = None
    if "is_data_truncated" not in st.session_state:
        st.session_state["is_data_truncated"] = None

    # generowanie
    if generate_button:
        is_output, df = handle_generating_output(page_text_part, output_type, story_depth, choices_per_chapter, filters_choice, selected_subject_names, fit_type, selected_date_range, selected_related, max_docs_number, user_query, kg, story_placeholder)
        st.session_state["other_output_type"] = None

    # gnerowanie z przycisku pod wynikiem
    if st.session_state.get("second_generate"):
        is_output, df = handle_generating_output(page_text_part, st.session_state["other_output_type"], story_depth, choices_per_chapter, filters_choice, selected_subject_names, fit_type, selected_date_range, selected_related, max_docs_number, user_query, kg, story_placeholder, second_generate=True)

    # wyświetlanie interaktywnej opowieści
    if st.session_state.get("interactive_story"):
        with story_placeholder.container():
            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                st.subheader(page_text_part.get("generated_story_header"))
            with col2:
                if st.session_state["story_depth"] and (st.session_state["choices_path"] is not None):
                    if st.session_state["story_depth"] == 0:
                        progress_value = 0
                        progress_text = f"{page_text_part.get('progress_label')} 0/0"
                    else:
                        progress_value = len(st.session_state["choices_path"]) / st.session_state["story_depth"]
                        progress_text = f"{page_text_part.get('progress_label')} {len(st.session_state['choices_path'])}/{st.session_state['story_depth']}"
                    st.progress(progress_value, text=progress_text)

            display_interactive_story(st.session_state.get("interactive_story"))
        is_output = True
        df = st.session_state.get("df")

    # wyświetlanie osi czasu
    if st.session_state.get("timeline_fig"):
        df = st.session_state.get("df")
        fig = st.session_state.get("timeline_fig")
        description = st.session_state.get("timeline_description")

        st.divider()
        st.subheader(page_text_part.get("timeline_header"))
        display_timeline(fig, description, df, page_text_part)
        is_output = True

    # przycisk do zmiany typu wyniku i tabela z dokumentami źródłowymi
    if output_type and is_output:
        st.divider()
        st.markdown(page_text_part.get("ai_generated_content_warning"))
        if st.session_state["is_data_truncated"]:
            st.write(f"*{page_text_part.get('data_truncated_info')} {len(df)}.*")

        current_output_type =  st.session_state["other_output_type"] or output_type
        other_output_types = page_text_part.get("output_type_options").copy()
        other_output_types.remove(current_output_type)
        st.space("small")
        st.subheader(page_text_part.get("other_output_types_info"), text_alignment="left")
        status_placeholder = st.empty()
        with st.container(horizontal=True, horizontal_alignment="left"):
            for other_output_type in other_output_types:
                st.button(other_output_type, width=350, key=other_output_type, type="primary", on_click=second_button_callback, args=(status_placeholder, page_text_part.get("button_clicked_info"), other_output_type, ))
        st.space("small")

        if df is not None or not df.empty:
            st.space("small")
            if st.session_state.get("language") == "en":
                st.write("*Note: Document titles were translated by AI and may not be entirely accurate*")
            with st.expander(page_text_part.get("expander_text")):
                for idx, row in df.iterrows():
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.markdown(f"**{row['title']}**")
                        st.caption(f"{row['subjects']}")
                    with col2:
                        st.text(row['date_display'])
                    with col3:
                        if row['url']:
                            st.link_button(page_text_part.get("open_document_button"), row['url'], width="stretch")
                    st.divider()

    # formularz do oceny aplikacji i informacji zwrotnej od użytkownika
    st.space("xxlarge")
    rating, type, comment, submit_button = display_feedback_form()
    handle_feedback_submission(rating, type, comment, submit_button)


def display_whole_filters_sections(page_text_part, dates_range):
    global user_query
    user_query = None

    col1, col2 = st.columns([0.8, 0.2])
    col1.header(page_text_part.get("filters_header"))
    is_advanced_mode_on = col2.container(horizontal_alignment="right", height="stretch", vertical_alignment="bottom").toggle(page_text_part["advanced_mode_label"], help=page_text_part.get("advanced_mode_help_text"), value=False)
    st.space("xsmall")

    # Elementy do wyboru, które potrzebują się odświeżać zanim formularz zostanie wysłany
    with st.container(horizontal_alignment="center"):
        output_type, story_depth, choices_per_chapter = display_result_type_options(page_text_part, is_advanced_mode_on)
        filters_choice = display_filters_choice(page_text_part)

    # Formularz z filtrami
    with st.form("filter_form", border=False):
        with st.container(border=True):
            # podstawowe filtry
            if filters_choice == page_text_part.get("filters_choice_options")[0]:
                selected_subject_names, fit_type = display_subjects_choice(page_text_part, is_advanced_mode_on)
                selected_date_range = display_date_range_choice(page_text_part, dates_range)
                user_query = None

            # zapytanie tekstowe
            elif filters_choice == page_text_part.get("filters_choice_options")[1]:
                user_query = display_text_query(page_text_part)
                selected_subject_names = []
                fit_type = None
                selected_date_range = []

            elif filters_choice == page_text_part.get("filters_choice_options")[2]:
                selected_subject_names, selected_date_range, fit_type, user_query = display_recommended_subjects(page_text_part)

        # wspólne opcje
        selected_related, max_docs_number = display_additional_documents_checkbox(page_text_part, is_advanced_mode_on)

        with st.container(horizontal_alignment="center"):
            button_status_placeholder = st.empty()
            generate_button = st.form_submit_button(page_text_part.get("generate_button_label"), on_click=show_button_status, args=(button_status_placeholder, page_text_part.get("button_clicked_info"),), type="primary", width=350)

    return output_type, story_depth, choices_per_chapter, filters_choice, selected_subject_names, fit_type, selected_date_range, selected_related, max_docs_number, generate_button, user_query

def handle_generating_output(page_text_part, output_type, story_depth, choices_per_chapter, filters_choice, selected_subject_names, fit_type, selected_date_range, selected_related, max_docs_number, user_query, kg, story_placeholder, second_generate=False):
    is_output = False
    if second_generate:
        # przy kolejnym generowaniu nie szukamy ponownie danych
        df = st.session_state["df"]
        data = convert_dataframe_to_data(df)
    else:
        st.session_state["is_data_truncated"] = False
        allowed_documents_amount = 300
        with st.spinner(page_text_part.get("getting_data_spinner_text")):
            if filters_choice == page_text_part.get("filters_choice_options")[0] or filters_choice == page_text_part.get("filters_choice_options")[2]:
                data = get_data_based_on_selected_filters(
                    selected_subject_names,
                    selected_date_range,
                    selected_related,
                    max_docs_number,
                    kg,
                    fit_type=fit_type
                )
            elif filters_choice == page_text_part.get("filters_choice_options")[1]:
                data = get_data_based_on_text_query(user_query, kg, selected_related, max_docs_number)
            if not data:
                if fit_type == "or":
                    st.warning(page_text_part.get("no_documents_warning"))
                else:
                    st.warning(page_text_part.get("no_documents_warning2"))
                return is_output, None
            elif len(data) > allowed_documents_amount:
                data = data[:300]
                st.session_state["is_data_truncated"] = True
            df = convert_data_to_dataframe(data)

    reset_interactive_story_and_timeline()

    if output_type == page_text_part.get("historical_story"):
        with story_placeholder.container():
            with st.spinner(page_text_part.get("generating_story_spinner_text")):
                story = generate_historical_story_from_data(data, user_query)

            if story:
                st.divider()
                st.subheader(page_text_part.get("generated_story_header"))
                display_historical_story(story)
                is_output = True
            else:
                st.warning(page_text_part.get("no_story_warning"))
        st.session_state["df"] = df

    elif output_type == page_text_part.get("interactive_story"):
        with story_placeholder.container():
            with st.spinner(page_text_part.get("generating_story_spinner_text")):
                story = generate_interactive_story_from_data(data, story_depth, choices_per_chapter, user_query)
            if story:
                st.session_state["interactive_story"] = story
                is_output = True
            else:
                st.warning(page_text_part.get("no_story_warning"))
        st.session_state["df"] = df

    elif output_type == page_text_part.get("timeline"):
        with story_placeholder.container():
            with st.spinner(page_text_part.get("generating_timeline_spinner_text")):
                df = convert_data_to_dataframe(data)
                timeline = generate_timeline(df)
                description = generate_timeline_description(df)
            if timeline:
                st.session_state["timeline_fig"] = timeline
                st.session_state["timeline_description"] = description
                is_output = True
            else:
                st.warning(page_text_part.get("no_timeline_warning"))
        st.session_state["df"] = df

    else:
        st.error(page_text_part.get("no_story_type_warning"))
    st.session_state["second_generate"] = False

    return is_output, df

def second_button_callback(placeholder, text, other_output_type):
    show_button_status(placeholder, text)
    st.session_state["second_generate"] = True
    st.session_state["other_output_type"] = other_output_type

def reset_interactive_story_and_timeline():
    """
    Resetuje stan interaktywnej opowieści, umożliwiając rozpoczęcie od nowa.
    """
    st.session_state["story_depth"] = None
    st.session_state["choices_path"] = None
    st.session_state["interactive_story"] = None
    st.session_state["df"] = None
    st.session_state["timeline_fig"] = None
    st.session_state["timeline_description"] = None