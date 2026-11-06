import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import html
import re

import streamlit as st
import streamlit.components.v1 as components
import os

from app.inference import MovieRecommender

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CINÉMA | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_recommender():
    """
    Load the recommendation model once
    and reuse it across Streamlit interactions.
    """
    return MovieRecommender()

# ============================================================
# 2. CAROUSEL CONTENT
# ============================================================

slides = [
    {
        "title": "Interstellar",
        "subtitle": "2014 · A journey beyond the boundaries of space and time.",
        "category": "SCIENCE FICTION",
        "image": (
            "https://miro.medium.com/v2/resize%3Afit%3A1400/"
            "0%2AYBFq5aI2-rYajyyY.jpg"
        ),
    },
    {
        "title": "The Grand Budapest Hotel",
        "subtitle": "2014 · An extraordinary adventure in a wonderfully eccentric hotel.",
        "category": "COMEDY & ADVENTURE",
        "image": (
            "https://static.kino.de/wp-content/uploads/2018/04/"
            "grand-budapest-hotel-2013-film-rcm1200x627u.jpg"
        ),
    },
    {
        "title": "La La Land",
        "subtitle": "2016 · A beautiful story about love, dreams and music.",
        "category": "ROMANCE & MUSICAL",
        "image": (
            "https://m.media-amazon.com/images/M/"
            "MV5BZTJlZGQ2YTgtMmIyMi00YjlmLWJiYmItODNmOGJmYWQwMmQ0"
            "XkEyXkFqcGc%40._V1_FMjpg_UX2160_.jpg"
        ),
    },
    {
        "title": "The Dark Knight",
        "subtitle": "2008 · A legendary battle between justice and chaos.",
        "category": "CRIME & THRILLER",
        "image": (
           "https://imgix.bustle.com/uploads/image/2022/10/27/"
        "4dc0cc28-ffa0-451a-b72f-48d89a855f7c-001d6ac7-2wmlomqepndwbfsgqcrgcab3s4-scaled.jpg"
        "?crop=faces&fit=crop&fm=jpg&h=675&w=1200"
        ),
    },
]


# ============================================================
# 3. GLOBAL CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main background */

    .stApp {
        background:
            radial-gradient(
                circle at 10% 0%,
                rgba(118, 85, 217, 0.13),
                transparent 30%
            ),
            #10121F;

        color: #F0F1F8;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    header[data-testid="stHeader"] {
        background: rgba(16, 18, 31, 0.95);
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    /* Text */

    h1, h2, h3, p, label {
        color: #F0F1F8;
    }

    .brand {
        font-size: 1.2rem;
        font-weight: 900;
        letter-spacing: 4px;
        color: #FFFFFF;
    }

    .brand-accent {
        color: #A88AFF;
    }

    .section-label {
        color: #A88AFF;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 3px;
        margin-bottom: 7px;
    }

    .section-heading {
        font-size: 1.8rem;
        font-weight: 800;
        color: #FFFFFF;
        margin-top: 0;
        margin-bottom: 5px;
    }

    .muted {
        color: #A4A8BC;
    }

    /* Search form */

    div[data-testid="stForm"] {
        background: linear-gradient(
            135deg,
            rgba(37, 43, 70, 0.95),
            rgba(28, 31, 52, 0.95)
        );

        border: 1px solid rgba(168,138,255,0.25);
        border-radius: 20px;
        padding: 25px;
    }

    textarea,
    input {
        background-color: #171B2D !important;
        color: #FFFFFF !important;
        border-radius: 12px !important;
    }

    div[data-testid="stNumberInput"] button {
        color: #FFFFFF !important;
    }

    /* Search button */

    .stFormSubmitButton > button {
        background: linear-gradient(
            100deg,
            #7655D9,
            #E65383
        );

        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        font-weight: 800;
        min-height: 48px;
        transition: all 0.2s ease;
    }

    .stFormSubmitButton > button:hover {
        border: none;
        box-shadow: 0 0 22px rgba(230,83,131,0.35);
        transform: translateY(-2px);
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. BRAND HEADER
# ============================================================

st.markdown(
    '<div class="brand">NOUR <span class="brand-accent">CINÉMA.</span></div>',
    unsafe_allow_html=True,
)

st.caption("YOUR PERSONAL MOVIE DISCOVERY EXPERIENCE")

st.divider()


# ============================================================
# 5. AUTOMATIC CINEMATIC CAROUSEL
# ============================================================

#st.markdown(
#    '<div class="section-label">EXPLORE THE WORLD OF CINEMA</div>',
#    unsafe_allow_html=True,
#)

carousel_frames = []

for index, slide in enumerate(slides):

    frame = f"""
    <div class="slide"
         style="
            background-image:
            linear-gradient(
                90deg,
                rgba(10,13,27,0.92),
                rgba(10,13,27,0.48),
                rgba(10,13,27,0.12)
            ),
            url('{html.escape(slide["image"], quote=True)}?auto=format&fit=crop&w=1600&q=85');
            animation-delay: {index * 6}s;
         ">

        <div class="slide-content">

            <span class="category">
                {html.escape(slide["category"])}
            </span>

            <h1>
                {html.escape(slide["title"])}
            </h1>

            <p>
                {html.escape(slide["subtitle"])}
            </p>

            <div class="slide-indicator">
                DISCOVER SOMETHING NEW
            </div>

        </div>
    </div>
    """

    carousel_frames.append(frame)


carousel_document = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">

<style>

* {{
    box-sizing: border-box;
}}

html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: Arial, sans-serif;
}}

.carousel {{
    position: relative;
    width: 100%;
    height: 390px;
    overflow: hidden;
    border-radius: 22px;
    background: #171B2D;
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0 15px 45px rgba(0,0,0,0.35);
}}

.slide {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    background-size: cover;
    background-position: center;
    opacity: 0;
    animation: fadeSlides 24s infinite;
}}

.slide-content {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    padding: 45px;

    background: linear-gradient(
        0deg,
        rgba(10,13,27,0.35),
        transparent 75%
    );
}}

.category {{
    display: inline-block;
    width: fit-content;
    background: rgba(118,85,217,0.35);
    border: 1px solid rgba(255,255,255,0.25);
    color: white;
    padding: 9px 15px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 15px;
}}

.slide h1 {{
    color: #FFFFFF;
    font-size: clamp(30px, 5vw, 55px);
    font-weight: 850;
    line-height: 1.1;
    margin: 0 0 12px 0;
    text-shadow: 0 3px 15px rgba(0,0,0,0.5);
}}

.slide p {{
    color: #E4E5EF;
    font-size: 16px;
    margin: 0;
    max-width: 500px;
    line-height: 1.6;
}}

.slide-indicator {{
    color: #C7B5FF;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-top: 25px;
}}

@keyframes fadeSlides {{

    0% {{
        opacity: 0;
    }}

    4% {{
        opacity: 1;
    }}

    21% {{
        opacity: 1;
    }}

    25% {{
        opacity: 0;
    }}

    100% {{
        opacity: 0;
    }}
}}

@media (max-width: 600px) {{

    .carousel {{
        height: 300px;
    }}

    .slide-content {{
        padding: 22px;
    }}

    .slide p {{
        font-size: 13px;
    }}
}}

@media (prefers-reduced-motion: reduce) {{

    .slide {{
        animation: none;
    }}

    .slide:first-child {{
        opacity: 1;
    }}
}}

</style>
</head>

<body>

    <div class="carousel">
        {''.join(carousel_frames)}
    </div>

</body>
</html>
"""

components.html(
    carousel_document,
    height=410,
    scrolling=False,
)


# ============================================================
# 6. SEARCH SECTION
# ============================================================

st.write("")
st.write("")

st.markdown(
    '<div class="section-label">PERSONALISED DISCOVERY</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-heading">What are you in the mood for?</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Describe the movie you would love to watch. "
    "Your preferences and current mood help guide the recommendations."
)

with st.form("recommendation_form"):

    query = st.text_area(
        "Describe your ideal movie",
        placeholder=(
            "e.g. I want a funny movie to watch with friends, "
            "something entertaining and light-hearted..."
        ),
        height=110,
    )

    col1, col2 = st.columns(2)

    with col1:

        user_idx = st.number_input(
            "User index",
            min_value=0,
            value=0,
            step=1,
        )

    with col2:

        k = st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=50,
            value=10,
        )

    submitted = st.form_submit_button(
        "✦  Discover Movies",
        type="primary",
        use_container_width=True,
    )


# ============================================================
# 7. GENERATE RECOMMENDATIONS
# ============================================================

if submitted:

    st.session_state.pop("last_result", None)

    if not query.strip():

        st.warning(
            "Please describe what you would like to watch."
        )

    else:

        try:

            with st.spinner(
                "Finding films that match your mood..."
            ):

                recommender = get_recommender()

                result = recommender.recommend(
                    user_idx=int(user_idx),
                    query=query.strip(),
                    k=int(k)
                )

                # Convert DataFrame into a list of dictionaries
                # so the existing frontend can display it.
                result["recommendations"] = (
                    result["recommendations"]
                    .to_dict(orient="records")
                )

                st.session_state.last_result = result

        except ValueError as exc:

            st.error(str(exc))

        except Exception as exc:

            st.error(
                "Something went wrong while generating "
                "recommendations."
            )

            st.exception(exc)

# ============================================================
# 8. DISPLAY RECOMMENDATIONS
# ============================================================

if "last_result" in st.session_state:

    result = st.session_state.last_result

    recommendations = result.get(
        "recommendations",
        [],
    )

    st.write("")
    st.write("")

    st.markdown(
        '<div class="section-label">YOUR PERSONAL FILM COLLECTION</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">Picked for your mood.</div>',
        unsafe_allow_html=True,
    )




    # --------------------------------------------------------
    # 8A. MODEL INSIGHT
    # --------------------------------------------------------

    attention = float(
        result.get("attention_weight", 0)
    )

    insight_document = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>

    * {{
        box-sizing: border-box;
    }}

    html, body {{
        margin: 0;
        padding: 0;
        background: transparent;
        font-family: Arial, sans-serif;
    }}

    .insight {{
        background: linear-gradient(
            110deg,
            rgba(118,85,217,0.22),
            rgba(230,83,131,0.13)
        );
        border: 1px solid rgba(168,138,255,0.3);
        border-radius: 16px;
        padding: 20px;
        color: #FFFFFF;
    }}

    .label {{
        color: #A88AFF;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 3px;
        margin-bottom: 12px;
    }}

    .heading {{
        font-size: 17px;
        font-weight: 800;
        margin-bottom: 10px;
    }}

    .description {{
        color: #B9BED3;
        font-size: 14px;
        line-height: 1.7;
        margin: 0;
    }}

    .context {{
        color: #C6A9FF;
        font-weight: 800;
    }}

    .history {{
        color: #F09AB8;
        font-weight: 800;
    }}

    </style>
    </head>

    <body>

        <div class="insight">

            <div class="label">
                MODEL INSIGHT
            </div>

            <div class="heading">
                Context and preference fusion
            </div>

            <p class="description">

                Your current query contributes

                <span class="context">
                    {attention:.1%}
                </span>

                to the fusion representation.

                Historical user preferences contribute

                <span class="history">
                    {1 - attention:.1%}
                </span>.

            </p>

        </div>

    </body>
    </html>
    """

    components.html(
        insight_document,
        height=125,
        scrolling=False,
    )


    # --------------------------------------------------------
    # 8B. MOVIE RECOMMENDATION CARDS
    # --------------------------------------------------------

    if not recommendations:

        st.info(
            "No recommendations were returned."
        )

    else:

        for start in range(
            0,
            len(recommendations),
            2,
        ):

            columns = st.columns(2)

            for offset, column in enumerate(columns):

                index = start + offset

                if index >= len(recommendations):
                    continue

                movie = recommendations[index]

                rank = int(
                    movie.get("rank", index + 1)
                )

                raw_title = str(
                    movie.get("title", "Unknown title")
                )

                title = raw_title

                # Extract release year.

                year_match = re.search(
                    r"\s*\((\d{4})\)\s*$",
                    title,
                )

                year = ""

                if year_match:

                    year = year_match.group(1)

                    title = title[
                        :year_match.start()
                    ].strip()


                # Extract genres.

                genres = str(
                    movie.get("genres", "")
                )

                genre_list = [
                    genre.strip()
                    for genre in genres.split("|")
                    if (
                        genre.strip()
                        and genre.strip() != "(no genres listed)"
                    )
                ]

                genre_html = "".join(
                    (
                        '<span class="genre-tag">'
                        f'{html.escape(genre)}'
                        '</span>'
                    )
                    for genre in genre_list
                )


                # Recommendation score.

                score = float(
                    movie.get("score", 0)
                )


                # Rank styling.

                if rank == 1:

                    rank_class = "rank-one"

                    badge = (
                        '<span class="top-pick">'
                        '✦ TOP PICK'
                        '</span>'
                    )

                elif rank == 2:

                    rank_class = "rank-two"
                    badge = ""

                elif rank == 3:

                    rank_class = "rank-three"
                    badge = ""

                else:

                    rank_class = "rank-other"
                    badge = ""


                # Complete movie card HTML.

                card_document = f"""
                <!DOCTYPE html>
                <html>
                <head>

                <style>

                * {{
                    box-sizing: border-box;
                }}

                html, body {{
                    margin: 0;
                    padding: 0;
                    background: transparent;
                    font-family: Arial, sans-serif;
                }}

                .movie-card {{
                    background: linear-gradient(
                        145deg,
                        #222840,
                        #191E30
                    );

                    border: 1px solid rgba(255,255,255,0.10);
                    border-radius: 18px;
                    padding: 22px;
                    min-height: 230px;
                    color: #FFFFFF;

                    transition: transform 0.2s ease,
                                border-color 0.2s ease;
                }}

                .movie-top {{
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    margin-bottom: 18px;
                }}

                .rank {{
                    font-size: 38px;
                    font-weight: 900;
                    letter-spacing: -2px;
                }}

                .rank-one {{
                    background: linear-gradient(
                        120deg,
                        #FFE08A,
                        #E99B37
                    );

                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                }}

                .rank-two {{
                    background: linear-gradient(
                        120deg,
                        #E5E7F5,
                        #9D9ABF
                    );

                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                }}

                .rank-three {{
                    background: linear-gradient(
                        120deg,
                        #F6B18C,
                        #C87555
                    );

                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                }}

                .rank-other {{
                    background: linear-gradient(
                        120deg,
                        #A88AFF,
                        #E879AC
                    );

                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                }}

                .top-pick {{
                    background: rgba(233,189,101,0.13);
                    border: 1px solid rgba(233,189,101,0.35);
                    color: #E9BD65;
                    padding: 6px 10px;
                    border-radius: 20px;
                    font-size: 10px;
                    font-weight: 800;
                    letter-spacing: 1px;
                }}

                .movie-title {{
                    font-size: 20px;
                    font-weight: 800;
                    line-height: 1.4;
                    margin-bottom: 5px;
                    color: #FFFFFF;
                }}

                .movie-year {{
                    color: #A4A8BC;
                    font-size: 13px;
                    margin-bottom: 16px;
                }}

                .genre-tag {{
                    display: inline-block;
                    background: rgba(137,146,172,0.14);
                    border: 1px solid rgba(137,146,172,0.20);
                    color: #C7CBE0;
                    border-radius: 7px;
                    padding: 5px 8px;
                    margin: 3px 3px 3px 0;
                    font-size: 11px;
                }}

                .score-row {{
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    border-top: 1px solid rgba(255,255,255,0.10);
                    margin-top: 17px;
                    padding-top: 14px;
                }}

                .score-label {{
                    color: #A4A8BC;
                    font-size: 10px;
                    letter-spacing: 1px;
                }}

                .score-value {{
                    color: #B99AFF;
                    font-size: 16px;
                    font-weight: 800;
                }}

                </style>

                </head>

                <body>

                    <div class="movie-card">

                        <div class="movie-top">

                            <div class="rank {rank_class}">
                                #{rank:02d}
                            </div>

                            {badge}

                        </div>

                        <div class="movie-title">
                            {html.escape(title)}
                        </div>

                        <div class="movie-year">
                            {
                                html.escape(year)
                                if year
                                else "Movie recommendation"
                            }
                        </div>

                        <div>
                            {genre_html}
                        </div>

                        <div class="score-row">

                            <span class="score-label">
                                RECOMMENDATION SCORE
                            </span>

                            <span class="score-value">
                                {score:.3f}
                            </span>

                        </div>

                    </div>

                </body>
                </html>
                """

                with column:

                    components.html(
                        card_document,
                        height=255,
                        scrolling=False,
                    )


# ============================================================
# 9. FOOTER
# ============================================================

st.write("")
st.divider()

st.markdown(
    """
    <p style="
        text-align:center;
        color:#777F9B;
        font-size:0.8rem;
        letter-spacing:1px;
    ">
        CINÉMA · POWERED BY CONTEXT-AWARE AI
    </p>
    """,
    unsafe_allow_html=True,
)
