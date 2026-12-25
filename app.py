"""Plant quality monitor.   streamlit run app.py"""
import os
import secrets

import streamlit as st

from store import MIN_PASSWORD, Refused, Store
from views import account, plant

st.set_page_config(page_title="Plant quality monitor", page_icon=":material/monitoring:", layout="wide")


@st.cache_resource
def open_store():
    """Open the database. If it has no admin yet, make one from RPET_ADMIN_PASSWORD or print a setup code."""
    store, code = Store(), None
    if store.needs_setup():
        password = os.environ.get("RPET_ADMIN_PASSWORD")
        if password:
            store.create_first_admin("admin", password)
        else:
            code = f"{secrets.randbelow(10**8):08d}"
            print(f"\n  FIRST-TIME SETUP CODE: {code}\n  Type it on the web page to create the admin account.\n", flush=True)
    return store, code, {"wrong": 0}


def setup(store, code, tries):
    st.title("Create the admin account")
    st.write("This happens once. The setup code is in the **Command Prompt window** where you started the app.")
    with st.form("setup", width=440):
        typed = st.text_input("Setup code")
        name = st.text_input("Admin name")
        password = st.text_input("Password", type="password", help=f"At least {MIN_PASSWORD} characters")
        again = st.text_input("Password again", type="password")
        if st.form_submit_button("Create account", type="primary"):
            try:
                if tries["wrong"] >= 10:
                    raise Refused("Too many wrong codes. Restart the app to get a new one.")
                if not secrets.compare_digest(typed.strip().encode(), code.encode()):
                    tries["wrong"] += 1
                    raise Refused("That setup code is wrong.")
                if password != again:
                    raise Refused("The two passwords are different.")
                store.create_first_admin(name.strip(), password)
                st.session_state["user"] = store.sign_in(name.strip(), password)
                st.rerun()
            except Refused as e:
                account.show_error(e)


def sign_in(store, guests):
    st.title("Plant quality monitor")
    st.write("Sign in to upload plant data and keep your reports.")
    with st.form("signin", width=440):
        name = st.text_input("Name")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary", width="stretch"):
            try:
                st.session_state["user"] = store.sign_in(name.strip(), password)
                st.session_state.pop("guest", None)
                st.rerun()
            except Refused as e:
                account.show_error(e)
    if guests and st.button("Look around without an account", width=440):
        st.session_state["guest"] = True
        st.rerun()


def leave():
    st.session_state.clear()


store, code, tries = open_store()
if code and store.needs_setup():
    setup(store, code, tries)
    st.stop()

# Roles and access are read again on every click, so a blocked user is out at once.
user = st.session_state.get("user")
if user:
    user = st.session_state["user"] = store.still_valid(user)
settings = store.settings()
st.session_state["store"], st.session_state["settings"] = store, settings
if not user and not (settings["guests"] and st.session_state.get("guest")):
    sign_in(store, settings["guests"])
    st.stop()


def page(fn, title, icon, **k):
    return st.Page(fn, title=title, icon=f":material/{icon}:", **k)


new = page(account.new_report, "New report", "add_chart")
st.session_state["pages"] = {"new": new}
menu = {"": [page(account.home, "Home", "home", default=True), new]}
if user:
    menu[""] += [page(account.saved_reports, "Saved reports", "folder_open")]
menu["Simulated plant"] = [page(plant.live_plant, "Live plant", "sensors"),
                           page(plant.quality_estimate, "Quality estimate", "show_chart"),
                           page(plant.best_settings, "Best settings", "tune")]
menu["About"] = [page(plant.how_it_works, "How it works", "help"), page(plant.test_results, "Test results", "fact_check")]
if user:
    menu["Account"] = [page(account.activity, "Activity history", "history"), page(account.my_account, "My account", "person")]
if user and user.is_admin:
    menu["Admin"] = [page(account.users, "Users", "group"), page(account.ai_settings, "AI settings", "settings")]
chosen = st.navigation(menu)
with st.sidebar:
    st.write(f"**{user.name}** ({user.role})" if user else "Visiting without an account")
    st.button("Sign out" if user else "Sign in", on_click=leave, width="stretch")
try:
    chosen.run()
except Refused as e:
    account.show_error(e)
