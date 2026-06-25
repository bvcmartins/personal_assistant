"""Authentication configuration for the Personal Assistant Streamlit app."""
import os
from pathlib import Path
import streamlit as st
import streamlit_authenticator as stauth
from dotenv import load_dotenv

# Load environment variables from project root .env
load_dotenv(Path(__file__).resolve().parent.parent / '.env')


def get_authenticator():
    """Create and return the authenticator instance."""

    # Get credentials from environment
    username = os.getenv('ADMIN_USERNAME', 'admin')
    password_hash = os.getenv('ADMIN_PASSWORD_HASH', '').strip("'\"") or None
    cookie_key = os.getenv('COOKIE_KEY', 'default_cookie_key_change_me_in_production')

    if not password_hash:
        st.error("ADMIN_PASSWORD_HASH not set in environment variables")
        st.stop()

    # Configure credentials for streamlit-authenticator 0.4.x
    credentials = {
        'usernames': {
            username: {
                'name': 'Administrator',
                'password': password_hash
            }
        }
    }

    # Create authenticator
    authenticator = stauth.Authenticate(
        credentials,
        'personal_assistant_cookie',  # Cookie name
        cookie_key,                    # Cookie key for signing
        cookie_expiry_days=7,          # Cookie expiry
        auto_hash=False                # Password is already hashed
    )

    return authenticator


def require_authentication():
    """
    Require authentication to proceed. Returns True if authenticated.
    Call this at the top of your Streamlit app.
    """
    authenticator = get_authenticator()

    # Render login widget (0.4.x API - doesn't return values, uses session_state)
    authenticator.login()

    # Check authentication status from session state
    if st.session_state.get('authentication_status') is False:
        st.error('Username/password is incorrect')
        return False
    elif st.session_state.get('authentication_status') is None:
        st.warning('Please enter your username and password')
        return False
    else:
        # User is authenticated
        name = st.session_state.get('name', 'User')

        # Add logout button to sidebar
        with st.sidebar:
            st.write(f'Welcome, *{name}*')
            authenticator.logout('Logout', 'sidebar')

        return True
