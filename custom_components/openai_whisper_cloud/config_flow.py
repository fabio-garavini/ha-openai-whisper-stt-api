"""Config flow to set up the OpenAI Whisper Cloud integration."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import voluptuous as vol
from homeassistant import exceptions
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlowWithConfigEntry,
)
from homeassistant.const import CONF_API_KEY, CONF_MODEL, CONF_NAME, CONF_URL
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    BooleanSelector,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
from homeassistant.helpers.template import Template, TemplateError, is_template_string

from .const import (
    CONF_BASE_URL,
    CONF_FILE_FIELD,
    CONF_PROMPT,
    CONF_PROVIDER_TYPE,
    CONF_STREAMING,
    CONF_TEMPERATURE,
    CONFIG_MINOR_VERSION,
    CONFIG_VERSION,
    DEFAULT_CUSTOM_MODEL,
    DEFAULT_CUSTOM_NAME,
    DEFAULT_PROMPT,
    DEFAULT_STREAMING,
    DEFAULT_TEMPERATURE,
    DOMAIN,
    REQUEST_TIMEOUT,
)
from .whisper_provider import (
    PROVIDERS,
    WhisperProvider,
    get_provider,
    normalize_base_url,
)

_LOGGER = logging.getLogger(__name__)

PROVIDER_SELECTION_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_PROVIDER_TYPE): SelectSelector(
            SelectSelectorConfig(
                options=[
                    SelectOptionDict(value=provider.key, label=provider.name)
                    for provider in PROVIDERS.values()
                ],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
    }
)

# The prompt may contain long Home Assistant templates, so offer a
# multiline editor instead of a single line text box.
PROMPT_SELECTOR = TextSelector(
    TextSelectorConfig(multiline=True, type=TextSelectorType.TEXT)
)

TEMPERATURE_SCHEMA = vol.All(vol.Coerce(float), vol.Range(min=0, max=1))


@callback
def validate_prompt(hass: HomeAssistant, prompt: str) -> tuple[str, str] | None:
    """Check the prompt; return (form error key, error detail) or None.

    A prompt without template syntax is always valid. A prompt that
    contains templates must at least be syntactically correct; rendering
    happens at transcription time, so referenced entities do not need to
    exist yet when the settings are saved.

    The detail (the template engine error) is exposed to the form through
    the ``{error_detail}`` placeholder, so the user sees what is actually
    wrong instead of a generic message.
    """
    if not prompt or not is_template_string(prompt):
        return None
    try:
        Template(prompt, hass).ensure_valid()
    except TemplateError as err:
        return "invalid_prompt_template", str(err)
    return None


class CannotConnect(exceptions.HomeAssistantError):
    """Error to indicate we cannot connect to the provider."""


class InvalidAPIKey(exceptions.HomeAssistantError):
    """Error to indicate the API key is invalid."""


class UnauthorizedError(exceptions.HomeAssistantError):
    """Error to indicate the API key lacks the required permissions."""


class WhisperModelNotFound(exceptions.HomeAssistantError):
    """Error to indicate the selected model does not exist."""


async def validate_builtin_provider(
    hass: HomeAssistant, provider: WhisperProvider, model_name: str, api_key: str
) -> None:
    """Verify the API key and the selected model exist on a builtin provider."""
    session = async_get_clientsession(hass)
    models_url = f"{provider.base_url.rstrip('/')}/v1/models"
    # Providers without a GET /v1/models/{id} endpoint (e.g. Xiaomi MiMo)
    # are validated against the model list instead.
    url = models_url if provider.list_models_only else f"{models_url}/{model_name}"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with session.get(
            url, headers=headers, timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
        ) as response:
            _LOGGER.debug(
                "Model validation request to %s returned %d - %s",
                url,
                response.status,
                response.reason or "",
            )
            if response.status == 401:
                raise InvalidAPIKey
            if response.status == 403:
                raise UnauthorizedError
            if response.status == 404:
                raise WhisperModelNotFound
            if response.status != 200:
                raise CannotConnect

            if provider.list_models_only:
                try:
                    result = json.loads(await response.text(errors="replace"))
                    models = result.get("data", [])
                    model_ids = [
                        model.get("id") for model in models if isinstance(model, dict)
                    ]
                except (ValueError, AttributeError, TypeError):
                    # Unexpected payload shape: accept the endpoint and let a
                    # wrong model fail loudly at transcription time.
                    _LOGGER.debug(
                        "Model list on %s had an unexpected shape", models_url
                    )
                    return
                if model_name not in model_ids:
                    raise WhisperModelNotFound
    except (TimeoutError, aiohttp.ClientError) as err:
        _LOGGER.warning("Connection test to %s failed: %s", url, err)
        raise CannotConnect from err


def _loggable_url(url: str) -> str:
    """Remove credentials and sensitive URL components before logging."""
    parts = urlsplit(url)
    return urlunsplit(
        parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1], query="", fragment="")
    )


async def validate_custom_provider(
    hass: HomeAssistant, base_url: str, api_key: str
) -> None:
    """Perform a lenient connectivity check against a custom endpoint.

    Many self hosted servers do not implement the models endpoint, so any
    response other than an authentication failure or a connection error is
    accepted. Only clearly broken configurations are rejected.
    """
    session = async_get_clientsession(hass)
    base = normalize_base_url(base_url)
    # If the user already included a version prefix, also try the unversioned
    # models path before giving up.
    parts = urlsplit(base)
    path = parts.path
    candidates = [urlunsplit(parts._replace(path=f"{path}/v1/models"))]
    version = path.rsplit("/", 1)[-1]
    if version.startswith("v") and version[1:].isdigit():
        candidates.insert(0, urlunsplit(parts._replace(path=f"{path}/models")))

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    reachable = False
    for url in candidates:
        try:
            async with session.get(
                url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
            ) as response:
                reachable = True
                _LOGGER.debug(
                    "Custom endpoint check on %s returned %d",
                    _loggable_url(url),
                    response.status,
                )
                if response.status == 401:
                    raise InvalidAPIKey
                if response.status != 404:
                    # Endpoint answered; accept it without further strictness.
                    return
        except (TimeoutError, aiohttp.ClientError) as err:
            _LOGGER.debug(
                "Connection test to %s failed: %s",
                _loggable_url(url),
                type(err).__name__,
            )

    if not reachable:
        raise CannotConnect
    # Every candidate 404'd: the server is reachable, just has no models
    # endpoint. Accept it and let the transcription endpoint fail loudly at
    # runtime if it is also wrong.


def _options_schema(
    provider: WhisperProvider,
    values: dict[str, Any],
    *,
    temperature_required: bool = False,
) -> vol.Schema:
    """Build model and capability-dependent option fields."""
    schema: dict[Any, Any] = {}
    current_model = values.get(CONF_MODEL, provider.default_model)
    if provider.custom:
        schema[vol.Required(CONF_MODEL, default=current_model)] = cv.string
    else:
        model_names = [model.name for model in provider.models]
        if current_model not in model_names:
            current_model = provider.default_model
        schema[vol.Required(CONF_MODEL, default=current_model)] = vol.In(model_names)

    if provider.supports_temperature:
        marker = vol.Required if temperature_required else vol.Optional
        schema[
            marker(
                CONF_TEMPERATURE,
                default=values.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE),
            )
        ] = TEMPERATURE_SCHEMA
    if provider.supports_prompt:
        schema[
            vol.Optional(
                CONF_PROMPT,
                default=values.get(CONF_PROMPT, DEFAULT_PROMPT),
            )
        ] = PROMPT_SELECTOR
    if provider.supports_streaming:
        schema[
            vol.Optional(
                CONF_STREAMING,
                default=values.get(CONF_STREAMING, DEFAULT_STREAMING),
            )
        ] = BooleanSelector()
    return vol.Schema(schema)


def _builtin_schema(provider: WhisperProvider, api_key_optional: bool) -> vol.Schema:
    """Build the form schema for a builtin provider."""
    schema: dict[Any, Any] = {
        vol.Required(CONF_NAME, default=f"{provider.name} Whisper"): cv.string,
        vol.Optional(CONF_API_KEY)
        if api_key_optional
        else vol.Required(CONF_API_KEY): cv.string,
    }
    schema.update(_options_schema(provider, {}).schema)
    return vol.Schema(schema)


def _entry_options(
    provider: WhisperProvider, user_input: dict[str, Any]
) -> dict[str, Any]:
    """Keep only options supported by the selected provider."""
    options: dict[str, Any] = {CONF_MODEL: user_input[CONF_MODEL]}
    if provider.supports_temperature:
        options[CONF_TEMPERATURE] = user_input.get(
            CONF_TEMPERATURE, DEFAULT_TEMPERATURE
        )
    if provider.supports_prompt:
        options[CONF_PROMPT] = user_input.get(CONF_PROMPT, DEFAULT_PROMPT)
    if provider.supports_streaming:
        options[CONF_STREAMING] = user_input.get(CONF_STREAMING, DEFAULT_STREAMING)
    return options


CUSTOM_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_NAME, default=DEFAULT_CUSTOM_NAME): cv.string,
        vol.Required(CONF_URL): cv.string,
        vol.Optional(CONF_API_KEY): cv.string,
        **_options_schema(
            get_provider("custom"), {CONF_MODEL: DEFAULT_CUSTOM_MODEL}
        ).schema,
        vol.Optional(CONF_FILE_FIELD, default="file"): cv.string,
    }
)


class OptionsFlowHandler(OptionsFlowWithConfigEntry):
    """Handle Whisper Cloud options."""

    config_entry: ConfigEntry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage the provider options."""
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        provider = get_provider(self.config_entry.data[CONF_PROVIDER_TYPE])
        if user_input is not None:
            prompt_error = validate_prompt(
                self.hass, user_input.get(CONF_PROMPT, DEFAULT_PROMPT)
            )
            if prompt_error is None:
                return self.async_create_entry(
                    title="", data=_entry_options(provider, user_input)
                )
            errors[CONF_PROMPT], description_placeholders["error_detail"] = prompt_error

        schema = _options_schema(
            provider, dict(self.config_entry.options), temperature_required=True
        )
        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(schema, user_input or {}),
            errors=errors,
            description_placeholders=description_placeholders or None,
        )


class ConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle the Whisper Cloud UI config flow."""

    VERSION = CONFIG_VERSION
    MINOR_VERSION = CONFIG_MINOR_VERSION

    def __init__(self) -> None:
        """Initialize the config flow."""
        self._provider: WhisperProvider | None = None

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: ConfigEntry,
    ) -> OptionsFlowHandler:
        """Create the options flow handler."""
        return OptionsFlowHandler(config_entry)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the provider selection step."""
        errors: dict[str, str] = {}
        if user_input is not None:
            self._provider = get_provider(user_input[CONF_PROVIDER_TYPE])
            if self._provider.custom:
                return await self.async_step_custom()
            return await self.async_step_whisper()

        return self.async_show_form(
            step_id="user", data_schema=PROVIDER_SELECTION_SCHEMA, errors=errors
        )

    async def async_step_whisper(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle setup of a builtin provider."""
        assert self._provider is not None
        provider = self._provider
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}

        if user_input is not None:
            prompt_error = validate_prompt(
                self.hass, user_input.get(CONF_PROMPT, DEFAULT_PROMPT)
            )
            if prompt_error is None:
                try:
                    await validate_builtin_provider(
                        self.hass,
                        provider,
                        user_input[CONF_MODEL],
                        user_input.get(CONF_API_KEY, ""),
                    )
                except CannotConnect:
                    errors["base"] = "connection_error"
                except InvalidAPIKey:
                    errors[CONF_API_KEY] = "invalid_api_key"
                except UnauthorizedError:
                    errors["base"] = "unauthorized"
                except WhisperModelNotFound:
                    errors["base"] = "whisper_not_found"
                else:
                    return self.async_create_entry(
                        title=user_input[CONF_NAME],
                        data={
                            CONF_PROVIDER_TYPE: provider.key,
                            CONF_NAME: user_input[CONF_NAME],
                            CONF_API_KEY: user_input.get(CONF_API_KEY, ""),
                        },
                        options=_entry_options(provider, user_input),
                    )
            else:
                errors[CONF_PROMPT], description_placeholders["error_detail"] = (
                    prompt_error
                )

        return self.async_show_form(
            step_id="whisper",
            data_schema=self.add_suggested_values_to_schema(
                _builtin_schema(provider, False), user_input or {}
            ),
            errors=errors,
            description_placeholders=description_placeholders or None,
        )

    async def async_step_custom(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle setup of a custom OpenAI-compatible endpoint."""
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        provider = get_provider("custom")

        if user_input is not None:
            base_url = normalize_base_url(user_input[CONF_URL])
            prompt_error = validate_prompt(
                self.hass, user_input.get(CONF_PROMPT, DEFAULT_PROMPT)
            )
            if prompt_error is None:
                try:
                    cv.url(user_input[CONF_URL])
                    await validate_custom_provider(
                        self.hass, base_url, user_input.get(CONF_API_KEY, "")
                    )
                except vol.Invalid:
                    errors[CONF_URL] = "invalid_url"
                except CannotConnect:
                    errors["base"] = "connection_error"
                except InvalidAPIKey:
                    errors[CONF_API_KEY] = "invalid_api_key"
                else:
                    return self.async_create_entry(
                        title=user_input[CONF_NAME],
                        data={
                            CONF_PROVIDER_TYPE: "custom",
                            CONF_NAME: user_input[CONF_NAME],
                            CONF_BASE_URL: base_url,
                            CONF_API_KEY: user_input.get(CONF_API_KEY, ""),
                            CONF_FILE_FIELD: user_input.get(CONF_FILE_FIELD, "file"),
                        },
                        options=_entry_options(provider, user_input),
                    )
            else:
                errors[CONF_PROMPT], description_placeholders["error_detail"] = (
                    prompt_error
                )

        return self.async_show_form(
            step_id="custom",
            data_schema=self.add_suggested_values_to_schema(
                CUSTOM_SCHEMA, user_input or {}
            ),
            errors=errors,
            description_placeholders=description_placeholders or None,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfiguration of an existing entry."""
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        entry = self.hass.config_entries.async_get_entry(self.context["entry_id"])
        assert entry is not None
        provider = get_provider(entry.data[CONF_PROVIDER_TYPE])

        if user_input is not None:
            prompt_error = validate_prompt(
                self.hass, user_input.get(CONF_PROMPT, DEFAULT_PROMPT)
            )
            if prompt_error is None:
                try:
                    api_key = user_input.get(CONF_API_KEY) or entry.data.get(
                        CONF_API_KEY, ""
                    )
                    if provider.custom:
                        base_url = normalize_base_url(user_input[CONF_URL])
                        cv.url(user_input[CONF_URL])
                        await validate_custom_provider(self.hass, base_url, api_key)
                        new_data: dict[str, Any] = {
                            CONF_PROVIDER_TYPE: provider.key,
                            CONF_NAME: user_input[CONF_NAME],
                            CONF_BASE_URL: base_url,
                            CONF_API_KEY: api_key,
                            CONF_FILE_FIELD: user_input.get(
                                CONF_FILE_FIELD,
                                entry.data.get(CONF_FILE_FIELD, "file"),
                            ),
                        }
                    else:
                        await validate_builtin_provider(
                            self.hass, provider, user_input[CONF_MODEL], api_key
                        )
                        new_data = {
                            CONF_PROVIDER_TYPE: provider.key,
                            CONF_NAME: user_input[CONF_NAME],
                            CONF_API_KEY: api_key,
                        }
                except vol.Invalid:
                    errors[CONF_URL] = "invalid_url"
                except CannotConnect:
                    errors["base"] = "connection_error"
                except InvalidAPIKey:
                    errors[CONF_API_KEY] = "invalid_api_key"
                except UnauthorizedError:
                    errors["base"] = "unauthorized"
                except WhisperModelNotFound:
                    errors["base"] = "whisper_not_found"
                else:
                    # The update listener set up in async_setup_entry reloads the
                    # entry automatically.
                    self.hass.config_entries.async_update_entry(
                        entry,
                        title=user_input[CONF_NAME],
                        data=new_data,
                        options=_entry_options(provider, user_input),
                    )
                    return self.async_abort(reason="reconfigure_successful")
            else:
                errors[CONF_PROMPT], description_placeholders["error_detail"] = (
                    prompt_error
                )

        if provider.custom:
            option_values = dict(entry.options)
            option_values.setdefault(CONF_MODEL, DEFAULT_CUSTOM_MODEL)
            custom_fields: dict[Any, Any] = {
                vol.Required(
                    CONF_NAME,
                    default=entry.data.get(CONF_NAME, DEFAULT_CUSTOM_NAME),
                ): cv.string,
                vol.Required(CONF_URL): cv.string,
                vol.Optional(CONF_API_KEY): cv.string,
                **_options_schema(provider, option_values).schema,
                vol.Optional(
                    CONF_FILE_FIELD,
                    default=entry.data.get(CONF_FILE_FIELD, "file"),
                ): cv.string,
            }
            schema = vol.Schema(custom_fields)
            saved_values = {
                CONF_NAME: entry.data.get(CONF_NAME),
                CONF_URL: entry.data.get(CONF_BASE_URL),
                CONF_FILE_FIELD: entry.data.get(CONF_FILE_FIELD, "file"),
                **option_values,
            }
        else:
            schema = _builtin_schema(provider, api_key_optional=True)
            saved_values = {
                CONF_NAME: entry.data.get(CONF_NAME),
                CONF_MODEL: entry.options.get(CONF_MODEL, provider.default_model),
                CONF_TEMPERATURE: entry.options.get(
                    CONF_TEMPERATURE, DEFAULT_TEMPERATURE
                ),
                CONF_PROMPT: entry.options.get(CONF_PROMPT, DEFAULT_PROMPT),
                CONF_STREAMING: entry.options.get(CONF_STREAMING, DEFAULT_STREAMING),
            }
        # Preserve all submitted fields after validation errors, not just the prompt.
        suggested = saved_values | (user_input or {})

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                data_schema=schema, suggested_values=suggested
            ),
            errors=errors,
            description_placeholders=description_placeholders or None,
        )
