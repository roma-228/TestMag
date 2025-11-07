"""This file should be imported if and only if you want to run the UI locally."""

import base64
import logging
import time
from collections.abc import Iterable
from enum import Enum
from pathlib import Path
from typing import Any

import gradio as gr  # type: ignore
from fastapi import FastAPI
from gradio.themes.utils.colors import slate  # type: ignore
from injector import inject, singleton
from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole
from llama_index.core.types import TokenGen
from pydantic import BaseModel

from private_gpt.constants import PROJECT_ROOT_PATH
from private_gpt.di import global_injector
from private_gpt.open_ai.extensions.context_filter import ContextFilter
from private_gpt.server.chat.chat_service import ChatService, CompletionGen
from private_gpt.server.chunks.chunks_service import Chunk, ChunksService
from private_gpt.server.ingest.ingest_service import IngestService
from private_gpt.server.recipes.summarize.summarize_service import SummarizeService
from private_gpt.settings.settings import settings


logger = logging.getLogger(__name__)

THIS_DIRECTORY_RELATIVE = Path(__file__).parent.relative_to(PROJECT_ROOT_PATH)
# Should be "private_gpt/ui/avatar-bot.ico"
AVATAR_BOT = THIS_DIRECTORY_RELATIVE / "avatar-bot.ico"

# Custom assets
logo_path = THIS_DIRECTORY_RELATIVE / "assets/logo_lock.svg"
logo_svg = (
    f"data:image/svg+xml;base64,"
    f"{base64.b64encode(logo_path.read_bytes()).decode('utf-8')}"
)

UI_TAB_TITLE = "Private Local AI"

SOURCES_SEPARATOR = "<hr>Sources: \n"


class Modes(str, Enum):
    RAG_MODE = "RAG"
    SEARCH_MODE = "Пошук"
    BASIC_CHAT_MODE = "Класичний"


MODES: list[Modes] = [
    Modes.RAG_MODE,
    Modes.SEARCH_MODE,
    Modes.BASIC_CHAT_MODE,
]


class Source(BaseModel):
    file: str
    page: str
    text: str

    class Config:
        frozen = True

    @staticmethod
    def curate_sources(sources: list[Chunk]) -> list["Source"]:
        curated_sources = []

        for chunk in sources:
            doc_metadata = chunk.document.doc_metadata

            file_name = doc_metadata.get("file_name", "-") if doc_metadata else "-"
            page_label = doc_metadata.get("page_label", "-") if doc_metadata else "-"

            source = Source(file=file_name, page=page_label, text=chunk.text)
            curated_sources.append(source)
            curated_sources = list(
                dict.fromkeys(curated_sources).keys()
            )  # Unique sources only

        return curated_sources


@singleton
class PrivateGptUi:
    @inject
    def __init__(
        self,
        ingest_service: IngestService,
        chat_service: ChatService,
        chunks_service: ChunksService,
        summarizeService: SummarizeService,
    ) -> None:
        self._ingest_service = ingest_service
        self._chat_service = chat_service
        self._chunks_service = chunks_service
        self._summarize_service = summarizeService

        # Cache the UI blocks
        self._ui_block = None

        self._selected_filename = None

        # Initialize system prompt based on default mode
        default_mode_map = {mode.value: mode for mode in Modes}
        self._default_mode = default_mode_map.get(
            settings().ui.default_mode, Modes.RAG_MODE
        )
        self._system_prompt = self._get_default_system_prompt(self._default_mode)
        self.mode = self._default_mode

    def _chat(
        self, message: str, history: list[list[str]]
    ) -> Any:
        mode = self.mode

        def yield_deltas(completion_gen: CompletionGen) -> Iterable[str]:
            full_response: str = ""
            stream = completion_gen.response
            for delta in stream:
                if isinstance(delta, str):
                    full_response += str(delta)
                elif isinstance(delta, ChatResponse):
                    full_response += delta.delta or ""
                yield full_response
                time.sleep(0.02)

            if completion_gen.sources:
                full_response += SOURCES_SEPARATOR
                cur_sources = Source.curate_sources(completion_gen.sources)
                sources_text = "\n\n\n"
                used_files = set()
                for index, source in enumerate(cur_sources, start=1):
                    if f"{source.file}-{source.page}" not in used_files:
                        sources_text = (
                            sources_text
                            + f"{index}. {source.file} (page {source.page}) \n\n"
                        )
                        used_files.add(f"{source.file}-{source.page}")
                sources_text += "<hr>\n\n"
                full_response += sources_text
            yield full_response

        def yield_tokens(token_gen: TokenGen) -> Iterable[str]:
            full_response: str = ""
            for token in token_gen:
                full_response += str(token)
                yield full_response

        def build_history() -> list[ChatMessage]:
            history_messages: list[ChatMessage] = []

            for interaction in history:
                history_messages.append(
                    ChatMessage(content=interaction[0], role=MessageRole.USER)
                )
                if len(interaction) > 1 and interaction[1] is not None:
                    history_messages.append(
                        ChatMessage(
                            # Remove from history content the Sources information
                            content=interaction[1].split(SOURCES_SEPARATOR)[0],
                            role=MessageRole.ASSISTANT,
                        )
                    )

            # max 20 messages to try to avoid context overflow
            return history_messages[:20]

        new_message = ChatMessage(content=message, role=MessageRole.USER)
        all_messages = [*build_history(), new_message]
        # If a system prompt is set, add it as a system message
        if self._system_prompt:
            all_messages.insert(
                0,
                ChatMessage(
                    content=self._system_prompt,
                    role=MessageRole.SYSTEM,
                ),
            )
        match mode:
            case Modes.RAG_MODE:
                # Use only the selected file for the query
                context_filter = None
                if self._selected_filename is not None:
                    docs_ids = []
                    for ingested_document in self._ingest_service.list_ingested():
                        if (
                            ingested_document.doc_metadata["file_name"]
                            == self._selected_filename
                        ):
                            docs_ids.append(ingested_document.doc_id)
                    context_filter = ContextFilter(docs_ids=docs_ids)

                query_stream = self._chat_service.stream_chat(
                    messages=all_messages,
                    use_context=True,
                    context_filter=context_filter,
                )
                yield from yield_deltas(query_stream)
            case Modes.BASIC_CHAT_MODE:
                llm_stream = self._chat_service.stream_chat(
                    messages=all_messages,
                    use_context=False,
                )
                yield from yield_deltas(llm_stream)

            case Modes.SEARCH_MODE:
                response = self._chunks_service.retrieve_relevant(
                    text=message, limit=4, prev_next_chunks=0
                )

                sources = Source.curate_sources(response)

                yield "\n\n\n".join(
                    f"{index}. **{source.file} "
                    f"(page {source.page})**\n "
                    f"{source.text}"
                    for index, source in enumerate(sources, start=1)
                )


    # On initialization and on mode change, this function set the system prompt
    # to the default prompt based on the mode (and user settings).
    @staticmethod
    def _get_default_system_prompt(mode: Modes) -> str:
        p = ""
        match mode:
            # For query chat mode, obtain default system prompt from settings
            case Modes.RAG_MODE:
                p = settings().ui.default_query_system_prompt
            # For chat mode, obtain default system prompt from settings
            case Modes.BASIC_CHAT_MODE:
                p = settings().ui.default_chat_system_prompt
            # For summarization mode, obtain default system prompt from settings
            case _:
                p = ""
        return p

    @staticmethod
    def _get_default_mode_explanation(mode: Modes) -> str:
        match mode:
            case Modes.RAG_MODE:
                return "Отримуйте відповіді з урахуванням контексту з обраних файлів."
            case Modes.SEARCH_MODE:
                return "Знайдіть релевантні фрагменти тексту у обраних файлах."
            case Modes.BASIC_CHAT_MODE:
                return "Спілкуйтесь з LLM на основі його навчальних даних. Файли при цьому ігноруються."
            case _:
                return ""

    def _set_system_prompt(self, system_prompt_input: str) -> None:
        logger.info(f"Setting system prompt to: {system_prompt_input}")
        self._system_prompt = system_prompt_input

    def _set_explanatation_mode(self, explanation_mode: str) -> None:
        self._explanation_mode = explanation_mode

    def _set_current_mode(self, mode: Modes) -> Any:
        self.mode = mode
        self._set_system_prompt(self._get_default_system_prompt(mode))
        self._set_explanatation_mode(self._get_default_mode_explanation(mode))
        interactive = self._system_prompt is not None
        return [
            gr.update(placeholder=self._system_prompt, interactive=interactive),
            gr.update(value=self._explanation_mode),
        ]

    def _list_ingested_files(self) -> list[list[str]]:
        files = set()
        for ingested_document in self._ingest_service.list_ingested():
            if ingested_document.doc_metadata is None:
                # Skipping documents without metadata
                continue
            file_name = ingested_document.doc_metadata.get(
                "file_name", "[FILE NAME MISSING]"
            )
            files.add(file_name)
        return [[row] for row in files]

    def _upload_file(self, files: list[str]) -> None:
        logger.debug("Loading count=%s files", len(files))
        paths = [Path(file) for file in files]

        # remove all existing Documents with name identical to a new file upload:
        file_names = [path.name for path in paths]
        doc_ids_to_delete = []
        for ingested_document in self._ingest_service.list_ingested():
            if (
                ingested_document.doc_metadata
                and ingested_document.doc_metadata["file_name"] in file_names
            ):
                doc_ids_to_delete.append(ingested_document.doc_id)
        if len(doc_ids_to_delete) > 0:
            logger.info(
                "Uploading file(s) which were already ingested: %s document(s) will be replaced.",
                len(doc_ids_to_delete),
            )
            for doc_id in doc_ids_to_delete:
                self._ingest_service.delete(doc_id)

        self._ingest_service.bulk_ingest([(str(path.name), path) for path in paths])

    def _delete_all_files(self) -> Any:
        ingested_files = self._ingest_service.list_ingested()
        logger.debug("Deleting count=%s files", len(ingested_files))
        for ingested_document in ingested_files:
            self._ingest_service.delete(ingested_document.doc_id)
        return [
            gr.List(self._list_ingested_files()),
            gr.components.Button(interactive=False),
            gr.components.Button(interactive=False),
            gr.components.Textbox("Всі файли"),
        ]

    def _delete_selected_file(self) -> Any:
        logger.debug("Deleting selected %s", self._selected_filename)
        # Note: keep looping for pdf's (each page became a Document)
        for ingested_document in self._ingest_service.list_ingested():
            if (
                ingested_document.doc_metadata
                and ingested_document.doc_metadata["file_name"]
                == self._selected_filename
            ):
                self._ingest_service.delete(ingested_document.doc_id)
        return [
            gr.List(self._list_ingested_files()),
            gr.components.Button(interactive=False),
            gr.components.Button(interactive=False),
            gr.components.Textbox("Всі файли"),
        ]

    def _deselect_selected_file(self) -> Any:
        self._selected_filename = None
        return [
            gr.components.Button(interactive=False),
            gr.components.Button(interactive=False),
            gr.components.Textbox("Всі файли"),
        ]

    def _selected_a_file(self, select_data: gr.SelectData) -> Any:
        self._selected_filename = select_data.value
        return [
            gr.components.Button(interactive=True),
            gr.components.Button(interactive=True),
            gr.components.Textbox(self._selected_filename),
        ]

    def _build_ui_blocks(self) -> gr.Blocks:
        logger.debug("Creating the UI blocks")
        with gr.Blocks(
            title=UI_TAB_TITLE,
            theme=gr.themes.Soft(primary_hue="zinc"),
            css="""
                #app_header {
                    display: flex;
                    background-color: #6A5ACD; /* Сильний фіолетовий фон (як у кнопок) */
                    height: 80px;
                    border-radius: 8px;
                    justify-content: center; /* Центрування по горизонталі */
                    align-items: center; /* Центрування по вертикалі */
                    gap: 1rem;
                    width: 100%; /* Переконаємося, що блок займає всю ширину */
                }
                #app_header img {
                    height: 50%; /* Висота іконки */
                }
                #app_header h1 {
                    color: #FFF; /* Білий текст на фіолетовому фоні */
                    font-size: 2rem;
                    font-weight: bold;
                    margin: 0; /* Це важливо для ідеального вертикального центрування */
                }
                .contain { display: flex !important; flex-direction: column !important; }
                #component-0, #component-3, #component-10, #component-8  { height: 100% !important; }
                #chatbot { flex-grow: 1 !important; overflow: auto !important;}
                #col { height: calc(100vh - 112px - 16px) !important; }
                hr { margin-top: 1em; margin-bottom: 1em; border: 0; border-top: 1px solid #FFF; }
                footer { display: none ! important; }

                /*
                 * =============================================
                 * === Нова стилізація Аватара "AI" ===
                 * =============================================
                 */

                /* 1. Загальний контейнер для будь-якого аватара:
                 * - Задаємо розмір 40x40.
                 * - Робимо заокруглені кути 8px.
                 * - Готуємо його до центрування тексту "AI" за допомогою flexbox.
                 */
                .avatar-image {
                    width: 40px;
                    height: 40px;
                    border-radius: 8px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 16px;
                    font-weight: 700; /* <--- Запит на "жирним" */
                }

                /* 2. Стилізація АВАТАРА БОТА ("AI" + Градієнт)
                 * Використовуємо селектор .message-row.bot, щоб не зачепити аватар юзера.
                 */
                .message-row.bot .avatar-image {
                    /* Магія градієнтного тексту: */
                    color: transparent; /* 1. Робимо текст прозорим */
                    background-image: linear-gradient(45deg, #6A5ACD, #007BFF); /* 2. Задаємо градієнт як фон */
                    background-clip: text; /* 3. Обрізаємо фон за формою тексту */
                    -webkit-background-clip: text; /* 4. Префікс для сумісності */
                }

                /* 3. Додаємо сам текст "AI" в аватар бота */
                .message-row.bot .avatar-image::before {
                    content: "AI";
                }

                /* 4. Теми: Фон для СВІТЛОЇ теми (за замовчуванням) */
                .message-row.bot .avatar-image {
                    background-color: #FFFFFF; /* <--- Білий фон */
                    border: 1px solid #E5E7EB; /* Легка рамка для контрасту */
                }

                /* 5. Теми: Фон для ТЕМНОЇ теми */
                .dark .message-row.bot .avatar-image {
                    background-color: #000000; /* <--- Чорний фон */
                    border: 1px solid #374151; /* Темна рамка для контрасту */
                }

                /* 6. (БОНУС) Стилізація аватара ЮЗЕРА, щоб він не був порожнім
                 * Це зробить інтерфейс охайнішим.
                 */
                .message-row.user .avatar-image {
                    background-color: #F3F4F6;
                    border: 1px solid #E5E7EB;
                }
                .dark .message-row.user .avatar-image {
                    background-color: #374151;
                    border: 1px solid #4B5563;
                }
                /* ============================================= */

                button:has(span:contains("Надіслати")),
                button:has(span:contains("Send")) {
                    background-color: rgb(106, 90, 205) !important;
                    color: white !important;
                    border: none !important;
                }

                button:has(span:contains("Надіслати")):hover,
                button:has(span:contains("Send")):hover {
                    background-color: #5a4eae !important;
                }

                /* Темна тема */
                .dark button:has(span:contains("Надіслати")),
                .dark button:has(span:contains("Send")) {
                    background-color: rgb(106, 90, 205) !important;
                    color: white !important;
                    border: none !important;
                }

                .dark button:has(span:contains("Надіслати")):hover,
                .dark button:has(span:contains("Send")):hover {
                    background-color: #5a4eae !important;
                }
                .dark {
                    --body-background-fill: #1A1D2C;
                    --body-text-color: #E0E0E0;
                    --background-fill-primary: #2D3247;
                    --background-fill-secondary: #12141A;
                    --border-color-accent: #444444;
                    --border-color-primary: #444444;
                    --color-accent: #4b5563;
                    --color-text: #E0E0E0;
                    --shadow-drop: none;
                    --shadow-drop-lg: none;
                    --button-primary-background-fill: #6A5ACD;
                    --button-primary-text-color: #E0E0E0;
                    --button-secondary-background-fill: #4b5563;
                    --button-secondary-text-color: #E0E0E0;
                    --input-background-fill: #2D3247;
                    --input-border-color: #444444;
                    --input-text-color: #E0E0E0;
                    --input-placeholder-color: #8C8C8C;
                }
                .dark .gradio-container {
                    background-color: #1A1D2C;
                }
                .dark .gr-panel {
                    background-color: #2D3247;
                    border-color: #444444;
                }
                .dark .gr-button {
                    color: #E0E0E0;
                    background-color: #475569;
                    border-color: #475569;
                }
                .dark .gr-button:hover {
                    background-color: #00b394;
                }
                .dark .gr-button-primary {
                    background-color: #6A5ACD;
                    border-color: #6A5ACD;
                }
                .dark .gr-button-primary:hover {
                    background-color: #5a4eae;
                }
                .dark .gr-input {
                    background-color: #2D3247;
                    border-color: #444444;
                    color: #E0E0E0;
                }
                .dark .gr-input::placeholder {
                    color: #8C8C8C;
                }
                .dark .gr-chatbot {
                    background-color: #12141A;
                }
                .dark .gr-radio[elem_id="theme-radio"] .gr-form,
                .dark .gr-radio[label="Режим роботи"] .gr-form {
                    background-color: #12141A;
                }
                .dark .gr-icon {
                    color: #8C8C8C;
                }
                .dark hr {
                    border-top: 1px solid #444444;
                }
                /* Custom button styles for dark mode */
                .dark .gradio-button.primary {
                    background: rgb(106, 90, 205) !important;
                    color: white !important;
                    border: none !important;
                }
                .dark .gradio-button.primary:hover {
                    background: #4b5563 !important;
                    border: none !important;
                }
                /* Custom scrollbar styles for the files section in dark mode */
                .dark #files_section, .dark #chatbot {
                    scrollbar-width: thin;
                    scrollbar-color: #475569 #2D3247;
                }
                .dark #files_section::-webkit-scrollbar, .dark #chatbot::-webkit-scrollbar {
                    width: 8px;
                    height: 8px;
                }
                .dark #files_section::-webkit-scrollbar-track, .dark #chatbot::-webkit-scrollbar-track {
                    background: #2D3247;
                    border-radius: 10px;
                }
                .dark #files_section::-webkit-scrollbar-thumb, .dark #chatbot::-webkit-scrollbar-thumb {
                    background-color: #475569;
                    border-radius: 10px;
                    border: 2px solid #2D3247;
                }
                .dark #files_section::-webkit-scrollbar-thumb:hover, .dark #chatbot::-webkit-scrollbar-thumb:hover {
                    background-color: #64748b;
                }
                #theme-radio .gr-form {
                    display: flex;
                    gap: 10px;
                }
                #theme-radio .gr-form > div {
                    flex: 1;
                    display: flex;
                }
                #theme-radio .gr-radio-button {
                    flex: 1;
                    margin: 0;
                    padding: 10px;
                    text-align: center;
                }
                """,
        ) as blocks:
            with gr.Row():
                gr.HTML(
                    #f"<img src={logo_svg} alt='Private Local AI logo' />"
                    f"<h1>Private Local AI</h1>",
                    elem_id="app_header",
                )

            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    theme = gr.Radio(
                        ["Світла", "Темна", "Системна"],
                        label="Тема",
                        value="Системна",
                        elem_id="theme-radio",
                    )
                    default_mode = self._default_mode
                    mode = gr.Radio(
                        [mode.value for mode in MODES],
                        label="Режим роботи",
                        value=default_mode,
                    )

                    theme.change(
                        None,
                        theme,
                        js="""
                        (theme) => {
                            const body = document.querySelector('body');
                            const updateSystemTheme = () => {
                                if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
                                    body.classList.add('dark');
                                } else {
                                    body.classList.remove('dark');
                                }
                            };
                            if (window.systemThemeListener) {
                                window.matchMedia('(prefers-color-scheme: dark)').removeEventListener('change', window.systemThemeListener);
                            }
                            if (theme === 'Темна') {
                                body.classList.add('dark');
                            } else if (theme === 'Світла') {
                                body.classList.remove('dark');
                            } else if (theme === 'Системна') {
                                updateSystemTheme();
                                window.systemThemeListener = updateSystemTheme;
                                window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', window.systemThemeListener);
                            }
                        }
                        """,
                    )

                    explanation_mode = gr.Textbox(
                        placeholder=self._get_default_mode_explanation(default_mode),
                        show_label=False,
                        max_lines=3,
                        interactive=False,
                    )
                    with gr.Group(elem_id="files_section"):
                        gr.Radio(
                            [""],
                            label="Завантажені файли",
                            interactive=False,
                            visible=False,
                        )
                        upload_button = gr.components.UploadButton(
                            "Завантажити файл(и)",
                            type="filepath",
                            file_count="multiple",
                            size="sm",
                        )
                        ingested_dataset = gr.List(
                            self._list_ingested_files,
                            headers=["Назви файлів"],
                            height=235,
                            interactive=False,
                            render=False,  # Rendered under the button
                        )
                        upload_button.upload(
                            self._upload_file,
                            inputs=upload_button,
                            outputs=ingested_dataset,
                        )
                        ingested_dataset.change(
                            self._list_ingested_files,
                            outputs=ingested_dataset,
                        )
                        ingested_dataset.render()
                        deselect_file_button = gr.components.Button(
                            "Скасувати вибір вибраного файлу", size="sm", interactive=False
                        )
                        selected_text = gr.components.Textbox(
                            "Всі файли", label="Файли для запиту або видалення", max_lines=1
                        )
                        delete_file_button = gr.components.Button(
                            "🗑️ Видалити файл",
                            size="sm",
                            visible=settings().ui.delete_file_button_enabled,
                            interactive=False,
                        )
                        delete_files_button = gr.components.Button(
                            "⚠️ Видалити всі файли",
                            size="sm",
                            visible=settings().ui.delete_all_files_button_enabled,
                        )
                    deselect_file_button.click(
                        self._deselect_selected_file,
                        outputs=[
                            delete_file_button,
                            deselect_file_button,
                            selected_text,
                        ],
                    )
                    ingested_dataset.select(
                        fn=self._selected_a_file,
                        outputs=[
                            delete_file_button,
                            deselect_file_button,
                            selected_text,
                        ],
                    )
                    delete_file_button.click(
                        self._delete_selected_file,
                        outputs=[
                            ingested_dataset,
                            delete_file_button,
                            deselect_file_button,
                            selected_text,
                        ],
                    )
                    delete_files_button.click(
                        self._delete_all_files,
                        outputs=[
                            ingested_dataset,
                            delete_file_button,
                            deselect_file_button,
                            selected_text,
                        ],
                    )
                    system_prompt_input = gr.Textbox(
                        placeholder=self._system_prompt,
                        label="System Prompt",
                        lines=2,
                        interactive=True,
                        visible=False
                    )
                    # When mode changes, set default system prompt, and other stuffs
                    mode.change(
                        self._set_current_mode,
                        inputs=mode,
                        outputs=[system_prompt_input, explanation_mode],
                    )
                    
                    # On blur, set system prompt to use in queries
                    system_prompt_input.blur(
                        self._set_system_prompt,
                        inputs=system_prompt_input,
                    )

                    def get_model_label() -> str | None:
                        """Get model label from llm mode setting YAML.

                        Raises:
                            ValueError: If an invalid 'llm_mode' is encountered.

                        Returns:
                            str: The corresponding model label.
                        """
                        # Get model label from llm mode setting YAML
                        # Labels: local, openai, openailike, sagemaker, mock, ollama
                        config_settings = settings()
                        if config_settings is None:
                            raise ValueError("Settings are not configured.")

                        # Get llm_mode from settings
                        llm_mode = config_settings.llm.mode

                        # Mapping of 'llm_mode' to corresponding model labels
                        model_mapping = {
                            "llamacpp": config_settings.llamacpp.llm_hf_model_file,
                            "openai": config_settings.openai.model,
                            "openailike": config_settings.openai.model,
                            "azopenai": config_settings.azopenai.llm_model,
                            "sagemaker": config_settings.sagemaker.llm_endpoint_name,
                            "mock": llm_mode,
                            "ollama": config_settings.ollama.llm_model,
                            "gemini": config_settings.gemini.model,
                        }

                        if llm_mode not in model_mapping:
                            print(f"Invalid 'llm mode': {llm_mode}")
                            return None

                        return model_mapping[llm_mode]

                with gr.Column(scale=7, elem_id="col"):
                    # Determine the model label based on the value of PGPT_PROFILES
                    model_label = get_model_label()
                    if model_label is not None:
                        label_text = (
                            f"LLM: {settings().llm.mode} | Модель: {model_label}"
                        )
                    else:
                        label_text = f"LLM: {settings().llm.mode}"

                    # textbox_component = gr.Textbox(
                    #     placeholder="Введіть повідомлення...",  # українська підказка
                    #     show_label=False,
                    #     lines=1,
                    #     max_lines=6,
                    # )

                    _ = gr.ChatInterface(
                        self._chat,
                        chatbot=gr.Chatbot(
                            label=label_text,
                            show_copy_button=True,
                            elem_id="chatbot",
                            render=False,
                            avatar_images=(
                                None,
                                None,  # <--- КЛЮЧОВА ЗМІНА: Вимикаємо .ico файл
                            ),
                        ),
                        retry_btn=None,
                        undo_btn=None,
                        clear_btn="🗑️ Очистити чат",
                        submit_btn="Надіслати",
                        stop_btn="Зупинити",
                        #textbox=textbox_component,
                    )
            blocks.load(
                None,
                None,
                None,
                js="""
                () => {
                    const body = document.querySelector('body');
                    const updateSystemTheme = () => {
                        if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
                            body.classList.add('dark');
                        } else {
                            body.classList.remove('dark');
                        }
                    };
                    // Since the default is 'Системна', we run this on load.
                    updateSystemTheme();
                    window.systemThemeListener = updateSystemTheme;
                    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', window.systemThemeListener);
                }
                """
            )
        return blocks

    def get_ui_blocks(self) -> gr.Blocks:
        if self._ui_block is None:
            self._ui_block = self._build_ui_blocks()
        return self._ui_block

    def mount_in_app(self, app: FastAPI, path: str) -> None:
        blocks = self.get_ui_blocks()
        blocks.queue()
        logger.info("Mounting the gradio UI, at path=%s", path)
        gr.mount_gradio_app(app, blocks, path=path, favicon_path=AVATAR_BOT)


if __name__ == "__main__":
    ui = global_injector.get(PrivateGptUi)
    _blocks = ui.get_ui_blocks()
    _blocks.queue()
    _blocks.launch(debug=False, show_api=False)