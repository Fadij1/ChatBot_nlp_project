"""Our own short response templates (2–3 variants per kind).

Course topic: Chatbots — template-based response generation (the ELIZA-style
pattern -> template idea, applied to task-oriented dialogue: slot questions,
validation errors, confirmations, backend results). Spec §7.13 ``templates.py``.

Markers ``{name}`` are filled by :mod:`chatbot.response.engine` from the
dialogue context (slots, backend results, company facts); a marker without a
value gets a neutral fallback from :data:`MARKER_FALLBACKS`, so no template can
leave a brace in the reply. Kinds:

* ``greeting``, ``anything_else``, ``goodbye``, ``thanks_reply``, ``fallback``,
  ``out_of_scope``, ``empathy_prefix``, ``ticket_created``, ``handoff_start``,
  ``handoff_offhours``, ``request_cancelled``, ``kb_intro``;
* the dialogue manager's own kinds (P8): onboarding (``welcome``,
  ``ask_email_named``, ``ask_phone_optional``, ...), intent switch / resume,
  confirmation changes, KB tips, handoff messages, clarifications;
* ``ask_<slot>`` and ``invalid_<slot>`` for every slot of
  ``config/intents_schema.json`` (plus customer_name / email / phone);
* ``confirm_<intent>`` for every intent with ``confirm: true``;
* ``<backend_action>_<result>`` for every backend action and its results
  (``success`` / ``not_found`` / ``not_allowed`` / ``unknown_email``).

Variants are chosen with a seeded RNG when ``response.randomize_templates``
is true, else the first variant is used.
"""

from __future__ import annotations

import random
import re
from typing import Any

MARKER_RE = re.compile(r"\{([a-z_]+)\}")

TEMPLATES: dict[str, list[str]] = {
    # --- conversation flow ------------------------------------------------------------------------
    "greeting": [
        "Hi, I'm {bot_name}, {company_name}'s virtual assistant. How can I help you today?",
        "Hello! This is {bot_name} from {company_name}. What can I do for you?",
        "Welcome to {company_name} support. I'm {bot_name} - how can I help?",
    ],
    "anything_else": [
        "Is there anything else I can help you with?",
        "Can I help you with anything else today?",
        "Anything else I can do for you?",
    ],
    "goodbye": [
        "Thanks for contacting {company_name}. Have a great day!",
        "Goodbye, and thank you for choosing {company_name}!",
        "Take care! {company_name} support is here whenever you need us.",
    ],
    "goodbye_named": [
        "You're welcome, {first_name}. Have a great day!",
        "Thanks for contacting {company_name}, {first_name}. Take care!",
    ],
    "thanks_reply": [
        "You're welcome! Is there anything else I can help with?",
        "Happy to help! Anything else?",
        "My pleasure. Let me know if you need anything else.",
    ],
    "fallback": [
        "Sorry, I didn't quite get that. Could you rephrase it?",
        "I'm not sure I understood. Could you tell me a bit more about what you need?",
        "Sorry, I couldn't follow that. Could you say it in another way?",
    ],
    "out_of_scope": [
        "I can only help with {company_name} orders, accounts, payments, deliveries and devices. Is there something like that I can do for you?",
        "That's outside what I can help with, I'm afraid. I can help with orders, refunds, invoices, accounts and device issues.",
    ],
    "empathy_prefix": [
        "I'm sorry about the trouble.",
        "I understand how frustrating this is.",
        "I'm sorry you've had this experience.",
    ],
    "request_cancelled": [
        "No problem, I've cancelled that request. What else can I do for you?",
        "Okay, I won't go ahead with that. Anything else?",
    ],
    "kb_intro": [
        "Here's what I found:",
        "This should help:",
    ],
    "ticket_created": [
        "I've created ticket {ticket_id} for you. Our team will get back to you at {email} {ticket_response_time}.",
        "Done - your request is logged as ticket {ticket_id}. You'll hear from us at {email} {ticket_response_time}.",
    ],
    "handoff_start": [
        "I'm connecting you with a customer care executive now. I've shared the details of our conversation, so you won't need to repeat yourself.",
        "Let me pass you to one of our customer care team. They can see everything we've discussed so far.",
    ],
    "handoff_offhours": [
        "Our team is available {support_hours}. I've created ticket {ticket_id} and an executive will contact you at {email} as soon as we open.",
        "Our customer care team is offline right now (hours: {support_hours}). Your case is saved as ticket {ticket_id} and we'll reach out at {email} first thing.",
    ],
    # --- dialogue manager (P8) ---------------------------------------------------------------------------
    "welcome": [
        "Hi, I'm {bot_name}, {company_name}'s virtual assistant. May I have your name?",
        "Hello! I'm {bot_name}, the {company_name} virtual assistant. Before we start, may I have your name?",
    ],
    "ask_email_named": [
        "Nice to meet you, {first_name}! What's your email address?",
        "Thanks, {first_name}! What's the email address on your {company_name} account?",
    ],
    "ask_phone_optional": [
        "Thanks! And a phone number in case we need to call you? (type \"skip\" to skip)",
        "Got it. Could you also share a phone number for our team? You can type \"skip\" to skip it.",
    ],
    "account_found": [
        "I found your account - welcome back, {first_name}!",
        "Welcome back, {first_name} - I can see your account.",
    ],
    "onboarding_done": [
        "Great, you're all set. How can I help you today?",
        "Perfect, thanks. What can I do for you today?",
    ],
    "onboarding_done_resume": [
        "Thanks, {first_name}! Now, about {request_label}.",
        "Great, you're all set. Now, about {request_label}.",
    ],
    "request_first": [
        "Happy to help with that. First, may I have your name?",
        "Sure, I can help with that. Before we start, may I have your name?",
    ],
    "ack_request": [
        "Sure, I can help with that.",
        "Of course - let's sort that out.",
        "Happy to help with that.",
    ],
    "switch_intent": [
        "Sure - let's handle that first. I'll come back to {old_label} after.",
        "No problem, let's do that first. Then we'll get back to {old_label}.",
    ],
    "resume_intent": [
        "Now, back to {label}.",
        "Let's get back to {label}.",
    ],
    "skip_hint": [
        "(type \"skip\" if you don't have it)",
        "(or type \"skip\")",
    ],
    "confirm_change": [
        "No problem. What should I change ({slot_list})? Or say \"cancel\" to drop the request.",
        "Okay. Tell me what to change ({slot_list}), or say \"cancel\" if you'd rather not go ahead.",
    ],
    "yes_no_reminder": [
        "Sorry, was that a yes or a no?",
        "Just a yes or no, please.",
    ],
    "kb_tips": [
        "Sorry to hear that. Here are a few things to try: {tips} Did that solve the problem? (yes/no)",
        "That sounds annoying - let's try a few things first. {tips} Did that help? (yes/no)",
    ],
    "kb_tips_solved": [
        "Great, I'm glad that solved it!",
        "Good news - glad it works again!",
    ],
    "offer_agent_after_ticket": [
        "I've created a support ticket ({ticket_id}). Would you like to talk to a technician now? (yes/no)",
        "Your case is logged as ticket {ticket_id}. Shall I connect you with a technician now? (yes/no)",
    ],
    "offer_agent_declined": [
        "No problem. Ticket {ticket_id} stays open and our team will reply at {email} {ticket_response_time}.",
        "Okay. We'll follow up on ticket {ticket_id} by email ({email}) {ticket_response_time}.",
    ],
    "backend_alternative_question": [
        "Would that work for you? If not, I can connect you with a colleague. (yes/no)",
        "Is that okay for you? If not, a colleague can look at other options. (yes/no)",
    ],
    "alternative_accepted": [
        "Great.",
        "Good, glad that works.",
    ],
    "handoff_thanks": [
        "Thank you.",
        "Thanks for the details.",
    ],
    "handoff_explicit": [
        "Of course.",
        "Sure, I'll get you a person.",
    ],
    "handoff_need_details": [
        "Before I connect you, I need a couple of details so you won't have to repeat yourself.",
        "I'll connect you right after a couple of quick details.",
    ],
    "handoff_ticket": [
        "Your ticket number is {ticket_id}. Estimated wait: {wait}.",
        "Ticket: {ticket_id}. Estimated wait: {wait}.",
    ],
    "handoff_repeated_fallback": [
        "Sorry, I'm still having trouble understanding. Let me connect you with a person who can help.",
        "I'm sorry I couldn't follow. Let me get you someone from our team.",
    ],
    "handoff_slot_failed": [
        "I'm having trouble with that detail, so let me connect you with a colleague who can check it.",
        "That detail still doesn't check out on my side. A colleague will take a look with you.",
    ],
    "handoff_not_allowed": [
        "Okay, let me connect you with a colleague who can look at other options.",
        "Understood. A colleague will look at what else we can do.",
    ],
    "internal_error": [
        "Sorry, something went wrong on my side. Let me connect you with a colleague.",
    ],
    "agent_wait_notice": [
        "An agent will be with you shortly.",
        "Thanks for waiting - an agent will be with you shortly.",
    ],
    "handoff_resumed": [
        "{bot_name} is back. Anything else I can help you with?",
        "You're back with {bot_name}. Is there anything else I can do for you?",
    ],
    "clarify_sensitive": [
        "Just to confirm, do you want {intent_question}? (yes/no)",
        "Just to be sure: you'd like {intent_question}? (yes/no)",
    ],
    "clarify_rephrase": [
        "Sorry about that. Could you tell me in a few words what you need?",
        "My mistake. What can I help you with?",
    ],
    "option_order": [
        "Sure - what about your order: tracking it, cancelling it, changing it, or something else?",
        "Okay, an order question. Would you like to track, cancel or change an order, or something else?",
    ],
    "option_account": [
        "Sure - what do you need for your account: changing a detail, resetting your password, or something else?",
        "Okay, an account question. Is it about your details, your password, or something else?",
    ],
    "greeting_again": [
        "Hi again! How can I help you?",
        "Hello! What can I do for you?",
    ],
    "idle_affirm": [
        "Sure - what can I help you with?",
        "Great, what do you need?",
    ],
    "restart": [
        "No problem, let's start over. How can I help you?",
        "Okay, starting fresh. What can I do for you?",
    ],
    # --- customer details ---------------------------------------------------------------------------
    "ask_customer_name": [
        "Before we start, may I have your name?",
        "Could you tell me your name, please?",
    ],
    "ask_email": [
        "What's the email address on your {company_name} account?",
        "Could you share the email address you used for your order?",
    ],
    "ask_phone": [
        "What's the best phone number to reach you?",
        "Could you share a phone number where our team can reach you?",
    ],
    # --- slot questions -------------------------------------------------------------------------------
    "ask_order_number": [
        "Could you share your order number? It looks like ORD-123456 and you can find it in your confirmation email.",
        "What's the order number? You'll find it (ORD-123456) in your order confirmation email.",
    ],
    "ask_invoice_number": [
        "What's the invoice number? It looks like INV-2026-00123.",
        "Could you give me the invoice number (for example INV-2026-00123)?",
    ],
    "ask_new_address": [
        "What's the new delivery address? Please include the street, building and city.",
        "Please send me the full new address (street, building number and city).",
    ],
    "ask_city": ["Which city is that?", "Could you tell me the city?"],
    "ask_country": ["Which country should we deliver to?", "Could you tell me the country?"],
    "ask_refund_reason": [
        "Could you tell me briefly why you'd like a refund?",
        "What's the reason for the refund request?",
    ],
    "ask_refund_amount": [
        "How much would you like refunded?",
        "What amount are you requesting back?",
    ],
    "ask_payment_method": [
        "Which payment method did you use ({payment_methods})?",
        "How did you pay for it?",
    ],
    "ask_issue_description": [
        "Could you describe the problem in a few words?",
        "What exactly is going wrong? A short description helps a lot.",
    ],
    "ask_device_model": [
        "Which device is it? For example NovaBook Air 13 or NovaPhone X2.",
        "What's the device model?",
    ],
    "ask_serial_number": [
        "Could you share the device's serial number? It starts with SN- and is printed under the device or on the box.",
        "What's the serial number (SN-...)? You'll find it on the box or in Settings > About.",
    ],
    "ask_account_type": [
        "Which plan would you like: free, premium, business or student?",
        "Which account type do you want to switch to (free, premium, business or student)?",
    ],
    "ask_account_field": [
        "What would you like to change: your name, email, phone, address, password or payment method?",
        "Which detail of your account should we update?",
    ],
    "ask_change_details": [
        "What would you like to change in the order?",
        "Please tell me what you'd like to change.",
    ],
    "ask_review_text": [
        "We'd love to hear it - what would you like to tell us?",
        "Please go ahead and share your feedback.",
    ],
    # --- validation errors --------------------------------------------------------------------------
    "invalid_customer_name": ["Sorry, I didn't catch your name. Could you type it again?"],
    "invalid_email": [
        "That email doesn't look valid. Could you check it? It should look like name@example.com.",
        "Hmm, that email address seems incomplete. Could you type it again (name@example.com)?",
    ],
    "invalid_phone": [
        "That phone number doesn't look right. Could you send it again, with the country code if it's not Egyptian?",
        "I couldn't read that phone number. Please try again, e.g. 01012345678.",
    ],
    "invalid_order_number": [
        "That doesn't look like an order number. It should be ORD- followed by 6 digits, e.g. ORD-123456.",
        "Order numbers look like ORD-123456. Could you check yours?",
    ],
    "invalid_invoice_number": ["Invoice numbers look like INV-2026-00123. Could you check it?"],
    "invalid_new_address": ["Could you give the full address, including the street and the city?"],
    "invalid_city": ["Sorry, I didn't recognise that city. Could you write it again?"],
    "invalid_country": ["Sorry, I didn't recognise that country. Could you write it again?"],
    "invalid_refund_reason": ["Could you describe the reason in a few more words?"],
    "invalid_refund_amount": ["Please give the amount as a number, e.g. 1500 EGP."],
    "invalid_payment_method": ["Sorry, which payment method was it? We accept {payment_methods}."],
    "invalid_issue_description": ["Could you describe the problem in a few more words?"],
    "invalid_device_model": ["I couldn't match that to one of our devices. Could you check the model name?"],
    "invalid_serial_number": ["Serial numbers start with SN- followed by 8 to 12 letters or digits. Could you check it?"],
    "invalid_account_type": ["Our plans are free, premium, business and student. Which one would you like?"],
    "invalid_account_field": ["I can update your name, email, phone, address, password or payment method. Which one?"],
    "invalid_change_details": ["Could you describe the change in a few more words?"],
    "invalid_review_text": ["Could you tell us a little more?"],
    # --- confirmations --------------------------------------------------------------------------------
    "confirm_cancel_order": [
        "Just to confirm: you want to cancel order {order_number}?",
        "Shall I go ahead and cancel order {order_number}?",
    ],
    "confirm_change_shipping_address": [
        "Just to confirm: change the delivery address of order {order_number} to {new_address}?",
        "Shall I update order {order_number} to be delivered to {new_address}?",
    ],
    "confirm_set_up_shipping_address": [
        "Shall I save {new_address} as your default shipping address?",
        "Just to confirm: set {new_address} as your default delivery address?",
    ],
    "confirm_newsletter_subscription": [
        "Shall I {newsletter_action} {email} to the {company_name} newsletter?",
        "Just to confirm: {newsletter_action} {email} for our newsletter?",
    ],
    # --- backend results ------------------------------------------------------------------------------
    "get_order_status_success": [
        "Order {order_number} ({items}) is {status} and should arrive by {expected_delivery}.",
        "Here's the latest on order {order_number} ({items}): it's {status}, and the expected delivery date is {expected_delivery}.",
    ],
    "get_order_status_not_found": [
        "I couldn't find order {order_number} under your account. Could you double-check the number?",
        "I can't see an order {order_number} for your email. Could you check it?",
    ],
    "cancel_order_success": [
        "Done - order {order_number} is cancelled. Your refund will be processed within {refund_processing}.",
        "Order {order_number} has been cancelled. Any payment will be refunded within {refund_processing}.",
    ],
    "cancel_order_not_found": [
        "I couldn't find order {order_number} under your account, so I couldn't cancel it.",
    ],
    "cancel_order_not_allowed": [
        "Order {order_number} can't be cancelled because it's already {status}. Once it arrives, you can return it within {refund_window_days} days instead.",
        "I'm afraid order {order_number} is already {status}, so it can no longer be cancelled. You can return it within {refund_window_days} days of delivery.",
    ],
    "update_address_success": [
        "Done - order {order_number} will now be delivered to {new_address}.",
        "The delivery address of order {order_number} is updated to {new_address}.",
    ],
    "update_address_not_found": ["I couldn't find order {order_number} under your account."],
    "update_address_not_allowed": [
        "I can't change the address of order {order_number} because it's already {status}.",
    ],
    "save_default_address_success": [
        "Saved - {new_address} is now your default shipping address.",
        "Your default delivery address is now {new_address}.",
    ],
    "save_default_address_not_found": ["I couldn't find an account for {email}. Could you check the email address?"],
    "get_invoice_info_success": [
        "The invoice for order {order_number} is {invoice_number}, total {currency} {total}. You can download it from {orders_page}.",
        "Order {order_number} has invoice {invoice_number} ({currency} {total}). It's available in {orders_page}.",
    ],
    "get_invoice_info_not_found": ["I couldn't find an invoice for order {order_number} under your account."],
    "send_invoice_success": [
        "I've sent invoice {invoice_number} for order {order_number} to {email}.",
        "Invoice {invoice_number} is on its way to {email}.",
    ],
    "send_invoice_not_found": ["I couldn't find order {order_number} under your account, so I couldn't send its invoice."],
    "get_refund_status_success": [
        "The refund for order {order_number} is {refund_status} ({currency} {amount}, last update {updated_at}).",
        "Refund status for order {order_number}: {refund_status} - {currency} {amount}, updated on {updated_at}.",
    ],
    "get_refund_status_not_found": [
        "I can't find a refund for order {order_number}. If you'd like to request one, just tell me.",
    ],
    "send_password_reset_success": [
        "I've sent a password reset link to {email}. It's valid for {reset_link_hours} hours.",
        "Check your inbox at {email} - a reset link is on its way.",
    ],
    "send_password_reset_unknown_email": [
        "I couldn't find an account with {email}. Could you check the address, or would you like to create an account?",
    ],
    "toggle_newsletter_success": [
        "Done - {email} is now {newsletter_state} the {company_name} newsletter.",
        "All set: {email} is {newsletter_state} our newsletter.",
    ],
    "toggle_newsletter_unknown_email": ["I couldn't find an account with {email}. Could you check the address?"],
    "backend_error": [
        "Sorry, I couldn't reach our order system just now. Please try again in a moment.",
    ],
}

MARKER_FALLBACKS: dict[str, str] = {
    "order_number": "your order", "new_address": "the new address", "email": "your email address",
    "ticket_id": "a support ticket", "status": "being processed", "expected_delivery": "soon",
    "invoice_number": "your invoice", "total": "the order total", "amount": "the refund amount",
    "refund_status": "being processed", "updated_at": "recently", "customer_first_name": "",
    "newsletter_action": "update", "newsletter_state": "updated for", "ticket_response_time": "as soon as possible", "payment_methods": "card, cash on delivery and more",
    "refund_processing": "a few business days", "reset_link_hours": "24",
    "currency": "EGP", "refund_window_days": "14",
    "support_hours": "during our working hours", "orders_page": "the Orders section of your account",
    "bot_name": "Nova", "company_name": "NovaTech",
    "items": "your items", "first_name": "there", "request_label": "your request", "old_label": "your request",
    "label": "your request", "slot_list": "any detail", "tips": "", "wait": "a few minutes",
    "intent_question": "help with that",
}


def template_kinds() -> list[str]:
    return sorted(TEMPLATES)


def required_kinds(schema: dict[str, Any]) -> set[str]:
    """Every kind the dialogue manager may ask for, given the intent schema (spec §7.13 list)."""
    from chatbot.backend.mock_api import ACTION_RESULTS

    kinds = {"greeting", "anything_else", "goodbye", "fallback", "empathy_prefix", "ticket_created",
             "handoff_start", "handoff_offhours", "ask_customer_name", "ask_email", "ask_phone",
             # P8 dialogue manager
             "welcome", "ask_email_named", "ask_phone_optional", "onboarding_done", "onboarding_done_resume",
             "request_first", "ack_request", "switch_intent", "resume_intent", "confirm_change", "kb_tips",
             "offer_agent_after_ticket", "backend_alternative_question", "handoff_ticket", "agent_wait_notice",
             "handoff_resumed", "clarify_sensitive", "goodbye", "restart"}
    for slot in schema.get("slots", {}):
        kinds |= {f"ask_{slot}", f"invalid_{slot}"}
    for intent, spec in schema.get("intents", {}).items():
        if spec.get("confirm"):
            kinds.add(f"confirm_{intent}")
        action = spec.get("backend_action")
        if action:
            kinds |= {f"{action}_{r}" for r in ACTION_RESULTS[action]}
    return kinds


def choose(kind: str, rng: random.Random | None = None) -> str:
    """One variant of ``kind`` (random with ``rng``, else the first). KeyError for an unknown kind."""
    variants = TEMPLATES[kind]
    return rng.choice(variants) if rng is not None else variants[0]


def markers(template: str) -> list[str]:
    return MARKER_RE.findall(template)
