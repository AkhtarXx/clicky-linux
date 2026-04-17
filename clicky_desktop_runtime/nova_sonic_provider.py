"""
Amazon Nova 2 Sonic speech-to-speech provider for Clicky Linux.

Replaces the AssemblyAI STT + Polly TTS cascade with a single bidirectional
streaming connection to Bedrock. Audio goes in, audio comes out — no separate
transcription or TTS steps. Sub-700ms latency vs ~2-4s with the cascade.

This provider talks directly to Bedrock using AWS credentials on the machine.
No Cloudflare Worker needed for the voice path (Worker is still used for
Claude /chat in agent mode and normal chat).

Requirements:
  pip install aws-sdk-bedrock-runtime smithy-aws-core pyaudio
  AWS credentials configured (env vars, ~/.aws/credentials, or IAM role)

Usage:
  --voice-provider nova-sonic
  or: CLICKY_VOICE_PROVIDER=nova-sonic
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import queue
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple


NOVA_SONIC_MODEL_ID = "amazon.nova-2-sonic-v1:0"
NOVA_SONIC_FALLBACK_MODEL_ID = "amazon.nova-sonic-v1:0"
NOVA_SONIC_INPUT_SAMPLE_RATE = 16000
NOVA_SONIC_OUTPUT_SAMPLE_RATE = 24000
NOVA_SONIC_CHANNELS = 1
NOVA_SONIC_SAMPLE_SIZE_BITS = 16
NOVA_SONIC_CHUNK_SIZE = 1024  # frames per audio chunk

# 8-minute connection limit per AWS docs. We renew at 7 minutes to be safe.
NOVA_SONIC_CONNECTION_RENEWAL_SECONDS = 420

# Send silence keepalive every 30 seconds to prevent the 55-second idle timeout.
# Nova Sonic drops the bidirectional stream if no audio bytes arrive for 55s.
NOVA_SONIC_SILENCE_KEEPALIVE_INTERVAL_SECONDS = 30.0



class NovaSonicSession:
    """
    A single bidirectional streaming session with Nova 2 Sonic.

    Manages the full lifecycle:
      1. Open WebSocket to Bedrock
      2. Send session config + system prompt
      3. Stream mic audio in, receive audio + text out simultaneously
      4. Handle barge-in (user interrupts assistant)
      5. Close cleanly

    The session runs an asyncio event loop on a dedicated background thread.
    The public API is synchronous (called from Qt/pynput threads) and uses
    thread-safe queues to bridge into the async world.
    """

    def __init__(
        self,
        dependencies: Dict[str, Any],
        system_prompt: str,
        aws_region: Optional[str] = None,
        model_id: Optional[str] = None,
        voice_id: str = "matthew",
        on_assistant_text: Optional[Callable[[str], None]] = None,
        on_user_transcript: Optional[Callable[[str], None]] = None,
        on_audio_output: Optional[Callable[[bytes], None]] = None,
        on_session_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._bedrock_runtime = dependencies.get("aws_sdk_bedrock_runtime")
        self._smithy_core = dependencies.get("smithy_aws_core")

        if self._bedrock_runtime is None or self._smithy_core is None:
            raise RuntimeError(
                "Nova Sonic requires aws-sdk-bedrock-runtime and smithy-aws-core. "
                "Install with: pip install aws-sdk-bedrock-runtime smithy-aws-core"
            )

        self._region = aws_region or os.getenv("AWS_DEFAULT_REGION", "").strip() or os.getenv("AWS_REGION", "").strip() or "us-east-1"
        self._model_id = model_id or os.getenv("CLICKY_NOVA_SONIC_MODEL", "").strip() or NOVA_SONIC_MODEL_ID
        self._voice_id = os.getenv("CLICKY_NOVA_SONIC_VOICE", "").strip() or voice_id
        self._system_prompt = system_prompt

        self._on_assistant_text = on_assistant_text
        self._on_user_transcript = on_user_transcript
        self._on_audio_output = on_audio_output
        self._on_session_error = on_session_error

        self._prompt_name = str(uuid.uuid4())
        self._system_content_name = str(uuid.uuid4())
        self._audio_content_name = str(uuid.uuid4())

        self._is_active = False
        self._client: Any = None
        self._stream: Any = None

        # Audio chunks from the mic, queued for sending to Nova Sonic.
        self._outgoing_audio_queue: queue.Queue = queue.Queue(maxsize=200)
        self._stop_event = threading.Event()

        # The asyncio loop runs on a dedicated thread.
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the Nova Sonic session on a background thread."""
        self._stop_event.clear()
        self._async_thread = threading.Thread(
            target=self._run_async_loop,
            daemon=True,
            name="nova-sonic-session",
        )
        self._async_thread.start()

        # Wait for the session to be ready (or fail).
        deadline = time.monotonic() + 10.0
        while not self._is_active and not self._stop_event.is_set():
            if time.monotonic() > deadline:
                raise RuntimeError("Nova Sonic session did not start within 10 seconds.")
            time.sleep(0.05)

        if self._stop_event.is_set() and not self._is_active:
            raise RuntimeError("Nova Sonic session failed to start.")

    def send_audio_chunk(self, pcm16_bytes: bytes) -> None:
        """Thread-safe: enqueue a PCM16 audio chunk for streaming to Nova Sonic."""
        if not self._is_active:
            return
        try:
            self._outgoing_audio_queue.put_nowait(pcm16_bytes)
        except queue.Full:
            pass  # Drop oldest chunks rather than blocking the audio thread

    def stop(self) -> None:
        """Stop the session and clean up."""
        self._is_active = False
        self._stop_event.set()

        if self._async_loop is not None:
            self._async_loop.call_soon_threadsafe(self._async_loop.stop)

        if self._async_thread is not None:
            self._async_thread.join(timeout=5.0)

    def _run_async_loop(self) -> None:
        """Background thread: run the asyncio event loop for the Nova Sonic session."""
        self._async_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._async_loop)

        try:
            self._async_loop.run_until_complete(self._session_lifecycle())
        except Exception as lifecycle_error:
            error_message = f"Nova Sonic session error: {lifecycle_error}"
            print(f"[nova-sonic] {error_message}", file=sys.stderr)
            if self._on_session_error:
                self._on_session_error(error_message)
        finally:
            self._is_active = False
            self._stop_event.set()
            try:
                self._async_loop.close()
            except Exception:
                pass

    async def _session_lifecycle(self) -> None:
        """The full async lifecycle of a Nova Sonic session."""
        self._initialize_client()

        print("[nova-sonic] Opening bidirectional stream...", file=sys.stderr)
        await self._open_stream()
        print("[nova-sonic] Stream opened. Sending session config...", file=sys.stderr)

        await self._send_session_start()
        print("[nova-sonic] Session start sent. Sending prompt...", file=sys.stderr)

        await self._send_prompt_start()
        await self._send_system_prompt()
        print("[nova-sonic] System prompt sent. Starting audio input...", file=sys.stderr)

        await self._start_audio_input()
        print("[nova-sonic] Audio input started. Session is active.", file=sys.stderr)

        self._is_active = True

        # Run audio sending and response processing concurrently.
        send_task = asyncio.create_task(self._audio_send_loop())
        recv_task = asyncio.create_task(self._process_responses())

        # Wait until stop is requested or a task dies unexpectedly.
        done_tasks = set()
        while not self._stop_event.is_set():
            # Check if either task died (stream error, connection lost).
            for task in (send_task, recv_task):
                if task.done() and task not in done_tasks:
                    done_tasks.add(task)
                    exception = task.exception() if not task.cancelled() else None
                    if exception:
                        print(
                            f"[nova-sonic] Task died unexpectedly: {exception}",
                            file=sys.stderr,
                        )
                        self._stop_event.set()
                        break
            await asyncio.sleep(0.05)

        # Clean shutdown.
        send_task.cancel()
        recv_task.cancel()
        try:
            await asyncio.gather(send_task, recv_task, return_exceptions=True)
        except Exception:
            pass

        await self._end_audio_input()
        await self._end_session()

    def _initialize_client(self) -> None:
        """Initialize the Bedrock Runtime client with AWS credentials."""
        from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient
        from aws_sdk_bedrock_runtime.config import Config, HTTPAuthSchemeResolver, SigV4AuthScheme

        # The Smithy SDK's EnvironmentCredentialsResolver ONLY reads env vars, not
        # ~/.aws/credentials. If creds are in the file but not env vars, the SDK
        # silently hangs instead of raising an error. We fix this by loading creds
        # from the file into env vars before creating the resolver.
        self._ensure_aws_credentials_in_env()

        # Try multiple credential resolver imports for SDK version compatibility.
        credentials_resolver = None
        try:
            from smithy_aws_core.identity import EnvironmentCredentialsResolver
            credentials_resolver = EnvironmentCredentialsResolver()
        except ImportError:
            try:
                from smithy_aws_core.credentials_resolvers.environment import EnvironmentCredentialsResolver
                credentials_resolver = EnvironmentCredentialsResolver()
            except ImportError:
                raise RuntimeError(
                    "Could not import EnvironmentCredentialsResolver from smithy_aws_core. "
                    "Make sure smithy-aws-core is installed and up to date."
                )

        # Handle different SDK versions for auth config parameter names.
        try:
            config = Config(
                endpoint_uri=f"https://bedrock-runtime.{self._region}.amazonaws.com",
                region=self._region,
                aws_credentials_identity_resolver=credentials_resolver,
                http_auth_scheme_resolver=HTTPAuthSchemeResolver(),
                http_auth_schemes={"aws.auth#sigv4": SigV4AuthScheme()},
            )
        except TypeError:
            # Newer SDK versions use different parameter names.
            config = Config(
                endpoint_uri=f"https://bedrock-runtime.{self._region}.amazonaws.com",
                region=self._region,
                aws_credentials_identity_resolver=credentials_resolver,
                auth_scheme_resolver=HTTPAuthSchemeResolver(),
                auth_schemes={"aws.auth#sigv4": SigV4AuthScheme(service="bedrock")},
            )

        self._client = BedrockRuntimeClient(config=config)

    @staticmethod
    def _ensure_aws_credentials_in_env() -> None:
        """
        Load AWS credentials from ~/.aws/credentials into env vars if not already set.

        The Smithy SDK's EnvironmentCredentialsResolver only reads env vars. If the
        user has creds in ~/.aws/credentials (the standard boto3/CLI location) but not
        in env vars, the SDK silently hangs on stream open. This bridges the gap.
        """
        if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
            return  # Already set, nothing to do.

        credentials_path = os.path.expanduser("~/.aws/credentials")
        if not os.path.exists(credentials_path):
            return

        try:
            import configparser
            config = configparser.ConfigParser()
            config.read(credentials_path)

            profile = os.environ.get("AWS_PROFILE", "default")
            if profile not in config:
                return

            key_id = config[profile].get("aws_access_key_id", "").strip()
            secret_key = config[profile].get("aws_secret_access_key", "").strip()
            session_token = config[profile].get("aws_session_token", "").strip()

            if key_id and secret_key:
                os.environ["AWS_ACCESS_KEY_ID"] = key_id
                os.environ["AWS_SECRET_ACCESS_KEY"] = secret_key
                if session_token:
                    os.environ["AWS_SESSION_TOKEN"] = session_token
                print(
                    f"[nova-sonic] Loaded AWS credentials from ~/.aws/credentials [{profile}]",
                    file=sys.stderr,
                )
        except Exception as cred_load_error:
            print(
                f"[nova-sonic] Failed to load ~/.aws/credentials: {cred_load_error}",
                file=sys.stderr,
            )

    async def _open_stream(self) -> None:
        """Open the bidirectional stream to Nova Sonic."""
        from aws_sdk_bedrock_runtime.client import InvokeModelWithBidirectionalStreamOperationInput

        self._stream = await self._client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=self._model_id)
        )

    async def _send_event(self, event_dict: Dict[str, Any]) -> None:
        """Send a JSON event to the bidirectional stream."""
        from aws_sdk_bedrock_runtime.models import (
            InvokeModelWithBidirectionalStreamInputChunk,
            BidirectionalInputPayloadPart,
        )

        event_json = json.dumps(event_dict)
        event = InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=event_json.encode("utf-8"))
        )
        await self._stream.input_stream.send(event)

    async def _send_session_start(self) -> None:
        await self._send_event({
            "event": {
                "sessionStart": {
                    "inferenceConfiguration": {
                        "maxTokens": 1024,
                        "topP": 0.9,
                        "temperature": 0.7,
                    },
                    "turnDetectionConfiguration": {
                        "endpointingSensitivity": "HIGH",
                    },
                }
            }
        })

    async def _send_prompt_start(self) -> None:
        await self._send_event({
            "event": {
                "promptStart": {
                    "promptName": self._prompt_name,
                    "textOutputConfiguration": {
                        "mediaType": "text/plain",
                    },
                    "audioOutputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": NOVA_SONIC_OUTPUT_SAMPLE_RATE,
                        "sampleSizeBits": NOVA_SONIC_SAMPLE_SIZE_BITS,
                        "channelCount": NOVA_SONIC_CHANNELS,
                        "voiceId": self._voice_id,
                        "encoding": "base64",
                        "audioType": "SPEECH",
                    },
                }
            }
        })

    async def _send_system_prompt(self) -> None:
        system_content_name = self._system_content_name

        await self._send_event({
            "event": {
                "contentStart": {
                    "promptName": self._prompt_name,
                    "contentName": system_content_name,
                    "type": "TEXT",
                    "interactive": True,
                    "role": "SYSTEM",
                    "textInputConfiguration": {
                        "mediaType": "text/plain",
                    },
                }
            }
        })

        await self._send_event({
            "event": {
                "textInput": {
                    "promptName": self._prompt_name,
                    "contentName": system_content_name,
                    "content": self._system_prompt,
                }
            }
        })

        await self._send_event({
            "event": {
                "contentEnd": {
                    "promptName": self._prompt_name,
                    "contentName": system_content_name,
                }
            }
        })

    async def _start_audio_input(self) -> None:
        await self._send_event({
            "event": {
                "contentStart": {
                    "promptName": self._prompt_name,
                    "contentName": self._audio_content_name,
                    "type": "AUDIO",
                    "interactive": True,
                    "role": "USER",
                    "audioInputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": NOVA_SONIC_INPUT_SAMPLE_RATE,
                        "sampleSizeBits": NOVA_SONIC_SAMPLE_SIZE_BITS,
                        "channelCount": NOVA_SONIC_CHANNELS,
                        "audioType": "SPEECH",
                        "encoding": "base64",
                    },
                }
            }
        })

    async def _end_audio_input(self) -> None:
        try:
            await self._send_event({
                "event": {
                    "contentEnd": {
                        "promptName": self._prompt_name,
                        "contentName": self._audio_content_name,
                    }
                }
            })
        except Exception:
            pass

    async def _end_session(self) -> None:
        try:
            await self._send_event({
                "event": {
                    "promptEnd": {
                        "promptName": self._prompt_name,
                    }
                }
            })
            await self._send_event({
                "event": {
                    "sessionEnd": {}
                }
            })
            await self._stream.input_stream.close()
        except Exception as close_error:
            print(f"[nova-sonic] Session close error: {close_error}", file=sys.stderr)

    async def _audio_send_loop(self) -> None:
        """
        Pull PCM16 chunks from the queue and stream them to Nova Sonic.
        When no real audio is available, sends silence keepalives every 30 seconds
        to prevent the 55-second idle timeout from killing the connection.
        """
        last_audio_sent_at_monotonic = time.monotonic()

        while not self._stop_event.is_set():
            try:
                # Use asyncio-friendly polling to avoid blocking the event loop.
                audio_chunk = await asyncio.get_event_loop().run_in_executor(
                    None, self._get_audio_chunk_blocking
                )

                if audio_chunk is None:
                    # No real audio available — check if we need a silence keepalive.
                    elapsed_since_last_send = time.monotonic() - last_audio_sent_at_monotonic
                    if elapsed_since_last_send >= NOVA_SONIC_SILENCE_KEEPALIVE_INTERVAL_SECONDS:
                        # Send 50ms of silence (1600 bytes at 16kHz PCM16 mono) to keep
                        # the Bedrock connection alive.
                        silence_bytes = b"\x00" * 1600
                        encoded_silence = base64.b64encode(silence_bytes).decode("utf-8")
                        await self._send_event({
                            "event": {
                                "audioInput": {
                                    "promptName": self._prompt_name,
                                    "contentName": self._audio_content_name,
                                    "content": encoded_silence,
                                }
                            }
                        })
                        last_audio_sent_at_monotonic = time.monotonic()
                    continue

                encoded_audio = base64.b64encode(audio_chunk).decode("utf-8")
                await self._send_event({
                    "event": {
                        "audioInput": {
                            "promptName": self._prompt_name,
                            "contentName": self._audio_content_name,
                            "content": encoded_audio,
                        }
                    }
                })
                last_audio_sent_at_monotonic = time.monotonic()
            except asyncio.CancelledError:
                break
            except Exception as send_error:
                if not self._stop_event.is_set():
                    print(f"[nova-sonic] Audio send error: {send_error}", file=sys.stderr)
                break

    def _get_audio_chunk_blocking(self) -> Optional[bytes]:
        """Blocking get from the audio queue with a short timeout."""
        try:
            return self._outgoing_audio_queue.get(timeout=0.05)
        except queue.Empty:
            return None

    async def _process_responses(self) -> None:
        """Process response events from Nova Sonic (text, audio, errors)."""
        current_role = ""
        event_count = 0

        try:
            while not self._stop_event.is_set():
                try:
                    output = await self._stream.await_output()
                    result = await output[1].receive()
                except asyncio.CancelledError:
                    break
                except Exception as recv_error:
                    if not self._stop_event.is_set():
                        print(f"[nova-sonic] Receive error: {recv_error}", file=sys.stderr)
                    break

                if not (result.value and result.value.bytes_):
                    continue

                try:
                    response_data = result.value.bytes_.decode("utf-8")
                    json_data = json.loads(response_data)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

                if "event" not in json_data:
                    # Log unexpected non-event responses (errors, etc.)
                    print(f"[nova-sonic] Non-event response: {response_data[:300]}", file=sys.stderr)
                    continue

                event = json_data["event"]
                event_count += 1

                # Log first few events for debugging session setup.
                if event_count <= 5:
                    event_keys = list(event.keys())
                    print(f"[nova-sonic] Event #{event_count}: {event_keys}", file=sys.stderr)

                # Track the current role (USER or ASSISTANT).
                if "contentStart" in event:
                    content_start = event["contentStart"]
                    current_role = content_start.get("role", "")
                    print(f"[nova-sonic] contentStart role={current_role}", file=sys.stderr)

                # User transcript (what Nova Sonic heard the user say).
                elif "textOutput" in event:
                    text = event["textOutput"].get("content", "")
                    if current_role == "USER" and text:
                        print(f"[nova-sonic] User transcript: {text[:100]}", file=sys.stderr)
                        if self._on_user_transcript:
                            self._on_user_transcript(text)
                    elif current_role == "ASSISTANT" and text:
                        print(f"[nova-sonic] Assistant text: {text[:100]}", file=sys.stderr)
                        if self._on_assistant_text:
                            self._on_assistant_text(text)

                # Audio output (assistant's voice).
                elif "audioOutput" in event:
                    audio_content = event["audioOutput"].get("content", "")
                    if audio_content and self._on_audio_output:
                        audio_bytes = base64.b64decode(audio_content)
                        self._on_audio_output(audio_bytes)

        except asyncio.CancelledError:
            pass
        except Exception as process_error:
            if not self._stop_event.is_set():
                print(f"[nova-sonic] Response processing error: {process_error}", file=sys.stderr)



class NovaSonicVoicePipeline:
    """
    High-level voice pipeline using Nova 2 Sonic.

    Replaces the entire AssemblyAI + Polly cascade with a single bidirectional
    stream. The desktop app calls this instead of the separate recorder +
    streaming session + TTS player when voice_provider is "nova-sonic".

    Lifecycle (mirrors the PTT flow):
      1. start_listening()  — opens mic + Nova Sonic session, audio streams live
      2. stop_listening()   — stops mic, Nova Sonic continues processing + responding
      3. Audio output plays automatically as Nova Sonic generates it
      4. on_interaction_complete callback fires when the turn is done

    Nova Sonic handles VAD, transcription, response generation, and speech
    synthesis all in one model. No separate TTS calls needed.
    """

    def __init__(
        self,
        dependencies: Dict[str, Any],
        system_prompt: str,
        on_user_transcript: Optional[Callable[[str], None]] = None,
        on_assistant_text: Optional[Callable[[str], None]] = None,
        on_status_update: Optional[Callable[[str], None]] = None,
        on_interaction_complete: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self._dependencies = dependencies
        self._system_prompt = system_prompt
        self._on_user_transcript = on_user_transcript
        self._on_assistant_text = on_assistant_text
        self._on_status_update = on_status_update
        self._on_interaction_complete = on_interaction_complete

        self._sounddevice = dependencies.get("sounddevice")
        self._pyaudio = dependencies.get("pyaudio")

        self._session: Optional[NovaSonicSession] = None
        self._mic_stream: Any = None
        self._playback_thread: Optional[threading.Thread] = None
        self._audio_playback_queue: queue.Queue = queue.Queue(maxsize=500)
        self._is_playing = False
        self._stop_playback = threading.Event()
        self._interrupt_lock = threading.Lock()

        self._accumulated_user_transcript = ""
        self._accumulated_assistant_text = ""

    def start_listening(self) -> None:
        """Open mic and Nova Sonic session. Audio streams bidirectionally."""
        self._accumulated_user_transcript = ""
        self._accumulated_assistant_text = ""
        self._stop_playback.clear()

        # Start audio playback thread.
        self._playback_thread = threading.Thread(
            target=self._playback_loop,
            daemon=True,
            name="nova-sonic-playback",
        )
        self._playback_thread.start()

        # Open Nova Sonic session.
        try:
            self._session = NovaSonicSession(
                dependencies=self._dependencies,
                system_prompt=self._system_prompt,
                on_user_transcript=self._handle_user_transcript,
                on_assistant_text=self._handle_assistant_text,
                on_audio_output=self._handle_audio_output,
                on_session_error=self._handle_session_error,
            )
            self._session.start()
        except Exception as session_error:
            error_msg = f"Nova Sonic session failed: {session_error}"
            print(f"[nova-sonic] {error_msg}", file=sys.stderr)
            if self._on_status_update:
                self._on_status_update(f"Error: {error_msg}")
            return

        # Open mic and stream audio to Nova Sonic.
        if self._sounddevice is not None:
            try:
                self._mic_stream = self._sounddevice.RawInputStream(
                    samplerate=NOVA_SONIC_INPUT_SAMPLE_RATE,
                    channels=NOVA_SONIC_CHANNELS,
                    dtype="int16",
                    blocksize=NOVA_SONIC_CHUNK_SIZE,
                    callback=self._mic_callback,
                )
                self._mic_stream.start()
            except Exception as mic_error:
                print(f"[nova-sonic] Mic open failed: {mic_error}", file=sys.stderr)
                if self._on_status_update:
                    self._on_status_update(f"Mic error: {mic_error}")

        if self._on_status_update:
            self._on_status_update("Listening (Nova Sonic)")

    def stop_listening(self) -> None:
        """
        Signal end of user's current speech turn.

        Does NOT close the mic — the mic stays open so Nova Sonic continues
        receiving audio. This is critical for barge-in: if the user starts
        speaking while the assistant is responding, Nova Sonic detects the
        new speech in the still-open audio stream and automatically stops
        its own output. Closing the mic here would break that.
        """
        if self._on_status_update:
            self._on_status_update("Processing (Nova Sonic)")

    def stop_session(self) -> None:
        """Fully stop the session, mic, and playback."""
        # NOW close the mic — session is over.
        if self._mic_stream is not None:
            try:
                self._mic_stream.stop()
                self._mic_stream.close()
            except Exception:
                pass
            self._mic_stream = None

        self._stop_playback.set()

        if self._session is not None:
            self._session.stop()
            self._session = None

        if self._playback_thread is not None:
            self._playback_thread.join(timeout=3.0)
            self._playback_thread = None

        if self._on_interaction_complete:
            self._on_interaction_complete(
                self._accumulated_user_transcript,
                self._accumulated_assistant_text,
            )

    def interrupt(self) -> None:
        """
        Interrupt current assistant playback (barge-in).

        Drains the local playback queue so the speaker goes silent immediately.
        The mic stays open — Nova Sonic's server-side VAD will detect the user
        speaking and stop generating on its end too. After the user finishes
        their new utterance, Nova Sonic will generate a fresh response and
        audio will start flowing into the (now empty) playback queue again.

        Uses a lock to prevent the race where _stop_playback is set and cleared
        while the playback loop is checking it, which could cause the loop to
        exit permanently.
        """
        with self._interrupt_lock:
            # Stop current playback.
            self._stop_playback.set()
            # Drain queued audio so nothing from the old response plays.
            while not self._audio_playback_queue.empty():
                try:
                    self._audio_playback_queue.get_nowait()
                except queue.Empty:
                    break
            self._is_playing = False
            # Reset the stop flag so the playback loop can resume for the next response.
            self._stop_playback.clear()

    def _mic_callback(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """Sounddevice mic callback — sends audio to Nova Sonic."""
        if self._session is not None:
            self._session.send_audio_chunk(bytes(indata))

    def _handle_user_transcript(self, text: str) -> None:
        self._accumulated_user_transcript = text
        if self._on_user_transcript:
            self._on_user_transcript(text)

    def _handle_assistant_text(self, text: str) -> None:
        self._accumulated_assistant_text += text
        if self._on_assistant_text:
            self._on_assistant_text(self._accumulated_assistant_text)

    def _handle_audio_output(self, audio_bytes: bytes) -> None:
        """Queue audio for playback."""
        try:
            self._audio_playback_queue.put_nowait(audio_bytes)
        except queue.Full:
            pass

    def _handle_session_error(self, error_message: str) -> None:
        if self._on_status_update:
            self._on_status_update(f"Error: {error_message}")

    def _playback_loop(self) -> None:
        """Background thread: play audio chunks from Nova Sonic through speakers."""
        # Try sounddevice first (already a dependency), fall back to pyaudio.
        if self._sounddevice is not None:
            self._playback_loop_sounddevice()
        elif self._pyaudio is not None:
            self._playback_loop_pyaudio()
        else:
            print("[nova-sonic] No audio output available (need sounddevice or pyaudio).", file=sys.stderr)

    def _playback_loop_sounddevice(self) -> None:
        """Play audio using sounddevice (already a required dependency)."""
        try:
            stream = self._sounddevice.RawOutputStream(
                samplerate=NOVA_SONIC_OUTPUT_SAMPLE_RATE,
                channels=NOVA_SONIC_CHANNELS,
                dtype="int16",
            )
            stream.start()
        except Exception as open_error:
            print(f"[nova-sonic] Audio output open failed: {open_error}", file=sys.stderr)
            # Retry once after a short delay — the audio device may be temporarily
            # locked by another process (e.g. wake word listener closing).
            time.sleep(0.5)
            try:
                stream = self._sounddevice.RawOutputStream(
                    samplerate=NOVA_SONIC_OUTPUT_SAMPLE_RATE,
                    channels=NOVA_SONIC_CHANNELS,
                    dtype="int16",
                )
                stream.start()
            except Exception as retry_open_error:
                print(f"[nova-sonic] Audio output retry failed: {retry_open_error}", file=sys.stderr)
                return

        try:
            while True:
                # Check stop flag under the interrupt lock to avoid the race where
                # interrupt() sets and clears the flag between our check and the
                # queue.get() call.
                with self._interrupt_lock:
                    if self._stop_playback.is_set():
                        # interrupt() is actively draining — wait briefly then retry.
                        continue

                try:
                    audio_data = self._audio_playback_queue.get(timeout=0.1)
                    self._is_playing = True
                    stream.write(audio_data)
                except queue.Empty:
                    self._is_playing = False
                    continue
        except Exception as play_error:
            print(f"[nova-sonic] Playback error: {play_error}", file=sys.stderr)
        finally:
            self._is_playing = False
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _playback_loop_pyaudio(self) -> None:
        """Play audio using PyAudio (optional dependency)."""
        pa = self._pyaudio.PyAudio()
        try:
            stream = pa.open(
                format=self._pyaudio.paInt16,
                channels=NOVA_SONIC_CHANNELS,
                rate=NOVA_SONIC_OUTPUT_SAMPLE_RATE,
                output=True,
            )
        except Exception as open_error:
            print(f"[nova-sonic] PyAudio output open failed: {open_error}", file=sys.stderr)
            pa.terminate()
            return

        try:
            while not self._stop_playback.is_set():
                try:
                    audio_data = self._audio_playback_queue.get(timeout=0.1)
                    self._is_playing = True
                    stream.write(audio_data)
                except queue.Empty:
                    self._is_playing = False
                    continue
        except Exception as play_error:
            print(f"[nova-sonic] PyAudio playback error: {play_error}", file=sys.stderr)
        finally:
            self._is_playing = False
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
            pa.terminate()


def is_nova_sonic_available(dependencies: Dict[str, Any]) -> bool:
    """Check if the Nova Sonic SDK dependencies are available."""
    return (
        dependencies.get("aws_sdk_bedrock_runtime") is not None
        and dependencies.get("smithy_aws_core") is not None
    )
