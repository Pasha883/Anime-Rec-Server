import sys
import pickle
import json
import os
import torch
from pathlib import Path
from utils import *
from options import args
from models import model_factory
import difflib

class AnimeRecommendationSystem:
    def __init__(self, checkpoint_path, dataset_path, animes_path, images_path, mal_urls_path, type_seq_path, genres_path):
        self.model = None
        self.dataset = None
        self.id_to_anime = {}
        self.id_to_url = {}
        self.id_to_mal_url = {}
        self.genres_path = genres_path
        self.id_to_genres = {}
        self.type_seq_path = type_seq_path
        self.id_to_type_seq = {}
        self.checkpoint_path = checkpoint_path
        self.dataset_path = dataset_path
        self.animes_path = animes_path
        self.images_path = images_path
        self.mal_urls_path = mal_urls_path
        self.load_model_and_data()

    def load_model_and_data(self):
        try:
            print("Loading model and data...")

            args.bert_max_len = 128

            dataset_path = Path(self.dataset_path)
            with dataset_path.open('rb') as f:
                self.dataset = pickle.load(f)["smap"]

            args.num_items = len(self.dataset)

            with open(self.animes_path, "r", encoding="utf-8") as file:
                self.id_to_anime = json.load(file)

            try:
                with open(self.images_path, "r", encoding="utf-8") as file:
                    self.id_to_url = json.load(file)
                print(f"Loaded {len(self.id_to_url)} image URLs")
            except Exception as e:
                print(f"Warning: Could not load image URLs: {str(e)}")
                self.id_to_url = {}

            try:
                with open(self.mal_urls_path, "r", encoding="utf-8") as file:
                    self.id_to_mal_url = json.load(file)
                print(f"Loaded {len(self.id_to_mal_url)} MAL URLs")
            except Exception as e:
                print(f"Warning: Could not load MAL URLs: {str(e)}")
                self.id_to_mal_url = {}

            try:
                with open(self.type_seq_path, "r", encoding="utf-8") as file:
                    self.id_to_type_seq = json.load(file)
                print(f"Loaded {len(self.id_to_type_seq)} type/sequel info")
            except Exception as e:
                print(f"Warning: Could not load type/sequel info: {str(e)}")
                self.id_to_type_seq = {}

            try:
                with open(self.genres_path, "r", encoding="utf-8") as file:
                    self.id_to_genres = json.load(file)
                print(f"Loaded {len(self.id_to_genres)} genre info")
            except Exception as e:
                print(f"Warning: Could not load genres: {str(e)}")
                self.id_to_genres = {}

            self.model = model_factory(args)
            self.load_checkpoint()

            print("Model loaded successfully!")

        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise e

    def load_checkpoint(self):
        try:
            with open(self.checkpoint_path, 'rb') as f:
                checkpoint = torch.load(f, map_location='cpu', weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
        except Exception as e:
            raise Exception(f"Failed to load checkpoint from {self.checkpoint_path}: {str(e)}")

    def get_anime_genres(self, anime_id):
        genres = self.id_to_genres.get(str(anime_id), [])
        return [genre for genre in genres[0]] if genres else []

    def get_all_animes(self):
        """Returns the complete list of all animes"""
        animes = []
        for k, v in self.id_to_anime.items():
            anime_name = v[0] if isinstance(v, list) and len(v) > 0 else str(v)
            animes.append((int(k), anime_name))
        animes.sort(key=lambda x: x[1])
        return animes

    def find_closest_anime(self, input_name):
     """Finds the closest matching anime to the input name - enhanced search (includes all titles)"""
     anime_names = {}

     # Collect all titles (main + alternative)
     for k, v in self.id_to_anime.items():
        anime_id = int(k)

        if isinstance(v, list) and len(v) > 0:
            # Main title
            main_title = v[0]
            anime_names[main_title.lower().strip()] = (anime_id, main_title)

            # Alternative titles (if available)
            if len(v) > 1:
                for alt_title in v[1:]:
                    if alt_title and isinstance(alt_title, str):
                        alt_title_clean = alt_title.strip()
                        if alt_title_clean:  # Empty string check
                            anime_names[alt_title_clean.lower()] = (anime_id, main_title)
        else:
            # Single title case
            title = str(v).strip()
            anime_names[title.lower()] = (anime_id, title)

     input_lower = input_name.lower().strip()

     # 1. Exact match check (all titles included)
     if input_lower in anime_names:
        return anime_names[input_lower]

     # 2. Word-based matching - are all input words present in anime name?
     input_words = input_lower.split()
     word_matches = []

     for anime_name_lower, (anime_id, main_title) in anime_names.items():
        anime_words = anime_name_lower.split()

        # Count how many input words are present in anime name
        matching_words = 0
        for input_word in input_words:
            for anime_word in anime_words:
                # Does the word appear within or start with the input word?
                if input_word in anime_word or anime_word.startswith(input_word):
                    matching_words += 1
                    break

        # Calculate match ratio
        match_ratio = matching_words / len(input_words)
        if match_ratio > 0:
            word_matches.append((match_ratio, anime_id, main_title, anime_name_lower))

     # Sort word matches (highest ratio first)
     word_matches.sort(key=lambda x: x[0], reverse=True)

     # 3. Return best word match if it exists and is good enough
     if word_matches and word_matches[0][0] >= 0.5:  # 50%+ word match
        return (word_matches[0][1], word_matches[0][2])

     # 4. Substring search - does input text appear within anime name?
     substring_matches = []
     for anime_name_lower, (anime_id, main_title) in anime_names.items():
        if input_lower in anime_name_lower:
            # Higher score if it appears at the beginning
            if anime_name_lower.startswith(input_lower):
                substring_matches.append((2, anime_id, main_title))
            else:
                substring_matches.append((1, anime_id, main_title))

     if substring_matches:
        substring_matches.sort(key=lambda x: x[0], reverse=True)
        return (substring_matches[0][1], substring_matches[0][2])

     # 5. Fuzzy matching (difflib) - last resort
     anime_name_list = list(anime_names.keys())
     close_matches = difflib.get_close_matches(
        input_lower,
        anime_name_list,
        n=10,  # Get more results
        cutoff=0.4  # Slightly increase cutoff
     )

     # Re-evaluate fuzzy match results with word-based scoring
     if close_matches:
        fuzzy_scores = []
        for match in close_matches:
            anime_id, main_title = anime_names[match]

            # Calculate word match score
            match_words = match.split()
            matching_words = 0
            for input_word in input_words:
                for match_word in match_words:
                    if input_word in match_word or match_word.startswith(input_word):
                        matching_words += 1
                        break

            word_score = matching_words / len(input_words) if input_words else 0
            similarity_score = difflib.SequenceMatcher(None, input_lower, match).ratio()

            # Combined score (word match + similarity)
            combined_score = (word_score * 0.7) + (similarity_score * 0.3)
            fuzzy_scores.append((combined_score, anime_id, main_title))

        # Return highest scoring result
        fuzzy_scores.sort(key=lambda x: x[0], reverse=True)
        return (fuzzy_scores[0][1], fuzzy_scores[0][2])

     return None

    def get_anime_image_url(self, anime_id):
        return self.id_to_url.get(str(anime_id), None)

    def get_anime_mal_url(self, anime_id):
        return self.id_to_mal_url.get(str(anime_id), None)

    def _is_hentai(self, anime_id):
        """Checks if the anime is hentai"""
        type_seq_info = self.id_to_type_seq.get(str(anime_id))
        if not type_seq_info or len(type_seq_info) < 3:
            return False
        return type_seq_info[2]

    def _get_type(self, anime_id):
        """Returns the anime type"""
        type_seq_info = self.id_to_type_seq.get(str(anime_id))
        if not type_seq_info or len(type_seq_info) < 2:
            return "Unknown"
        return type_seq_info[0]

    def get_recommendations(self, favorite_anime_ids, num_recommendations=20, filters=None):
        try:
            if not favorite_anime_ids:
                return [], [], "Please add some favorite animes first!"

            smap = self.dataset
            inverted_smap = {v: k for k, v in smap.items()}

            converted_ids = []
            for anime_id in favorite_anime_ids:
                if anime_id in smap:
                    converted_ids.append(smap[anime_id])

            if not converted_ids:
                return [], [], "None of the selected animes are in the model vocabulary!"

            # Normal recommendations
            target_len = 128
            padded = converted_ids + [0] * (target_len - len(converted_ids))
            input_tensor = torch.tensor(padded, dtype=torch.long).unsqueeze(0)

            max_predictions = min(500, len(inverted_smap))

            with torch.no_grad():
                logits = self.model(input_tensor)
                last_logits = logits[:, -1, :]
                top_scores, top_indices = torch.topk(last_logits, k=max_predictions, dim=1)

            recommendations = []
            scores = []

            for idx, score in zip(top_indices.numpy()[0], top_scores.detach().numpy()[0]):
                if idx in inverted_smap:
                    anime_id = inverted_smap[idx]

                    if anime_id in favorite_anime_ids:
                        continue

                    if str(anime_id) in self.id_to_anime:
                        # Filter check
                        if filters and not self._should_include_anime(anime_id, filters):
                            continue

                        anime_data = self.id_to_anime[str(anime_id)]
                        anime_name = anime_data[0] if isinstance(anime_data, list) and len(anime_data) > 0 else str(anime_data)
                        image_url = self.get_anime_image_url(anime_id)
                        mal_url = self.get_anime_mal_url(anime_id)

                        recommendations.append({
                            'id': anime_id,
                            'name': anime_name,
                            'score': float(score),
                            'image_url': image_url,
                            'mal_url': mal_url,
                            'genres': self.get_anime_genres(anime_id),
                            'type': self._get_type(anime_id)
                        })
                        scores.append(float(score))

                        if len(recommendations) >= num_recommendations:
                            break

            return recommendations, scores, f"Found {len(recommendations)} recommendations!"

        except Exception as e:
            return [], [], f"Error during prediction: {str(e)}"

    def _should_include_anime(self, anime_id, filters):
        """Checks whether the anime should be included based on filters"""
        if not filters:
            return True

        type_seq_info = self.id_to_type_seq.get(str(anime_id))
        if not type_seq_info or len(type_seq_info) < 2:
            return True

        anime_type = type_seq_info[0]
        is_sequel = type_seq_info[1] if len(type_seq_info) > 1 else False
        is_hentai = type_seq_info[2] if len(type_seq_info) > 2 else False

        # Hentai filter
        if not filters.get('show_hentai', True) and is_hentai:
            return False

        # Sequel filter
        if not filters.get('show_sequels', True) and is_sequel:
            return False

        # Type filters
        if not filters.get('show_movies', True) and anime_type == 'MOVIE':
            return False

        if not filters.get('show_tv', True) and anime_type == 'TV':
            return False

        if not filters.get('show_ova', True) and anime_type in ['ONA', 'OVA', 'SPECIAL']:
            return False

        return True


def get_user_input_animes(recommendation_system,favorite_animes):
    """Gets anime input from user"""
    print("\n" + "="*60)
    print("ANIME RECOMMENDATION SYSTEM")
    print("="*60)
    print("Enter your favorite anime names (type 'done' when finished):")
    print("The system will find the closest matches for your inputs.")
    print("-"*60)

    favorite_ids = []
    favorite_names = []


    for anime_input in favorite_animes:
        anime_input = anime_input.strip()

        result = recommendation_system.find_closest_anime(anime_input)

        if result:
            anime_id, anime_name = result
            if anime_id not in favorite_ids:
                favorite_ids.append(anime_id)
                favorite_names.append(anime_name)
                print(f"✓ Added: {anime_name}")
            else:
                print(f"! Already added: {anime_name}")
        else:
            print(f"✗ No close match found for: {anime_input}")


    return favorite_ids, favorite_names


def get_filters():

    filters = {}

    filters_qna = {
        "show_movies": ["Include Movies?", "yes"],
        "show_tv": ["Include TV Series?", "yes"],
        "show_ova": ["Include OVA/ONA/Special?", "yes"],
        "show_sequels": ["Include Sequels?", "no"],
        "show_hentai": ["Include Hentai?", "no"]
    }

    for key, qna in filters_qna.items():
        answer = qna[1].lower()
        filters[key] = answer == 'yes'

    return filters


def display_recommendations(recommendations, favorite_names):
    """Displays recommendations in a nice format"""
    print("\n" + "="*80)
    print("YOUR FAVORITE ANIMES:")
    print("="*80)
    for i, name in enumerate(favorite_names, 1):
        print(f"{i:2d}. {name}")

    print("\n" + "="*80)
    print("RECOMMENDATIONS FOR YOU:")
    print("="*80)

    if not recommendations:
        print("No recommendations found!")
        return

    for i, anime in enumerate(recommendations, 1):
        print(f"\n{i:2d}. {anime['name']}")
        print(f"    Score: {anime['score']:.4f}")
        print(f"    Type: {anime.get('type', 'Unknown')}")

        if anime['genres']:
            print(f"    Genres: {', '.join(anime['genres'])}")

        if anime['mal_url']:
            print(f"    MAL: {anime['mal_url']}")

        print("-" * 60)


def main(favorite_animes):
    # Temporary file names - you'll need to update these
    temp_files = {
        'checkpoint': '/Data/AnimeRatings/pretrained_bert.pth',
        'dataset': '/home/pasha/study/Vzlet/Jupyter Notebooks/Data/preprocessed/AnimeRatings_min_rating7-min_uc10-min_sc10-splitleave_one_out/dataset.pkl',
        'animes': '/home/pasha/study/Vzlet/Jupyter Notebooks/AnimeRecBERT-Hybrid/Data/animes.json',
        'images': '/home/pasha/study/Vzlet/Jupyter Notebooks/AnimeRecBERT-Hybrid/Data/id_to_url.json',
        'mal_urls': '/home/pasha/study/Vzlet/Jupyter Notebooks/AnimeRecBERT-Hybrid/Data/anime_to_malurl.json',
        'type_seq': '/home/pasha/study/Vzlet/Jupyter Notebooks/AnimeRecBERT-Hybrid/Data/anime_to_typenseq.json',
        'genres': '/home/pasha/study/Vzlet/Jupyter Notebooks/AnimeRecBERT-Hybrid/Data/id_to_genres.json'
    }

    # Update arguments
    args.checkpoint_path = temp_files['checkpoint']
    args.dataset_path = temp_files['dataset']
    args.animes_path = temp_files['animes']
    args.images_path = temp_files['images']
    args.mal_urls_path = temp_files['mal_urls']
    args.type_seq_path = temp_files['type_seq']
    args.genres_path = temp_files['genres']

    try:
        # File check
        for file_key, file_path in temp_files.items():
            if not os.path.exists(file_path):
                if file_key in ['checkpoint', 'dataset', 'animes']:  # Required files
                    print(f"Error: Required file {file_path} not found!")
                    sys.exit(1)
                else:
                    print(f"Warning: Optional file {file_path} not found.")

        # Start system
        print("Initializing recommendation system...")
        recommendation_system = AnimeRecommendationSystem(
            args.checkpoint_path,
            args.dataset_path,
            args.animes_path,
            args.images_path,
            args.mal_urls_path,
            args.type_seq_path,
            args.genres_path
        )

        print("System initialized successfully.")

        # Main loop

        # Get anime input from user
        favorite_ids, favorite_names = get_user_input_animes(recommendation_system, favorite_animes)

        # Get filter preferences
        filters = get_filters()

        num_recommendations = 50

        # Get recommendations
        print(f"\nGenerating recommendations...")
        recommendations, scores, message = recommendation_system.get_recommendations(
                favorite_ids,
                num_recommendations=num_recommendations,
                filters=filters
            )

        # Display results
        display_recommendations(recommendations, favorite_names)
        print(f"\n{message}")


        print("\nRecommendations generated successfully.")
        print("\nThank you for using AnimeRecBERT — enjoy watching!")

    except Exception as e:
        print(f"Failed to initialize recommendation system: {e}")
        sys.exit(1)


#if __name__ == "__main__":
    # Ranking doesn't matter
favorite_animes = ["Mushoku tensei",
                       "giji harem",
                       "the classroom of elite",
                       "86",
                       "shangri la frontier",
                       "hell's paradise",
                       "Dont toy with me miss nagatoro",
                       "vanitas no karte",
                       "made in abys"]

    # You can set filters in get_filters() function
    # You can filter Sequels, Tv Series, Movies, Ova/Ona/Special, Hentai

    # You can set "num_recommendations" variable for recommendation count

    # Model proved it's superior understanding of semantic and content associations by identifying most of the sequels.

#main(favorite_animes)

def init_rec_system():
    temp_files = {
        'checkpoint': '/home/apdontsov/animeRecSystem/Data/AnimeRatings/pretrained_bert.pth',
        'dataset': '/home/apdontsov/animeRecSystem/Data/preprocessed/AnimeRatings_min_rating7-min_uc10-min_sc10-splitleave_one_out/dataset.pkl',
        'animes': '/home/apdontsov/animeRecSystem/Data/animes.json',
        'images': '/home/apdontsov/animeRecSystem/Data/id_to_url.json',
        'mal_urls': '/home/apdontsov/animeRecSystem/Data/anime_to_malurl.json',
        'type_seq': '/home/apdontsov/animeRecSystem/Data/anime_to_typenseq.json',
        'genres': '/home/apdontsov/animeRecSystem/Data/id_to_genres.json'
    }

    # Update arguments
    args.checkpoint_path = temp_files['checkpoint']
    args.dataset_path = temp_files['dataset']
    args.animes_path = temp_files['animes']
    args.images_path = temp_files['images']
    args.mal_urls_path = temp_files['mal_urls']
    args.type_seq_path = temp_files['type_seq']
    args.genres_path = temp_files['genres']

    try:
        # File check
        for file_key, file_path in temp_files.items():
            if not os.path.exists(file_path):
                if file_key in ['checkpoint', 'dataset', 'animes']:  # Required files
                    print(f"Error: Required file {file_path} not found!")
                    sys.exit(1)
                else:
                    print(f"Warning: Optional file {file_path} not found.")

        # Start system
        print("Initializing recommendation system...")
        recommendation_system = AnimeRecommendationSystem(
            args.checkpoint_path,
            args.dataset_path,
            args.animes_path,
            args.images_path,
            args.mal_urls_path,
            args.type_seq_path,
            args.genres_path
        )

        print("System initialized successfully.")
        return recommendation_system
    except Exception as e:
        print(f"Failed to initialize recommendation system: {e}")
        sys.exit(1)

# ...existing code...

def interactive_shell(recommendation_system):
    """Simple interactive REPL for adding favorites and requesting recommendations."""
    favorite_ids = []
    favorite_names = []

    banner = (
        "\nInteractive AnimeRecBERT\n Model: Ai Hoshino v1.2\n"
        "Commands:\n"
        "  add_fav   - add favorite anime titles (type 'done' to finish)\n"
        "  clear_fav - clear favorite list\n"
        "  list_fav  - show current favorites\n"
        "  rec_anime - generate recommendations from current favorites\n"
        "  help      - show this message\n"
        "  exit      - quit\n"
    )
    print(banner)

    while True:
        try:
            cmd = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if cmd == "add_fav":
            print("Enter anime names (type 'done' to stop):")
            while True:
                try:
                    name = input("anime> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nStopping add_fav.")
                    break
                if name.lower() == "done":
                    break
                if not name:
                    continue
                result = recommendation_system.find_closest_anime(name)
                if result:
                    anime_id, anime_name = result
                    if anime_id not in favorite_ids:
                        favorite_ids.append(anime_id)
                        favorite_names.append(anime_name)
                        print(f"✓ Added: {anime_name} (id={anime_id})")
                    else:
                        print(f"! Already added: {anime_name}")
                else:
                    print(f"✗ Not found: {name}")

        elif cmd == "clear_fav":
            favorite_ids.clear()
            favorite_names.clear()
            print("Favorites cleared.")

        elif cmd == "list_fav":
            if not favorite_names:
                print("No favorites yet.")
            else:
                print("Current favorites:")
                for i, n in enumerate(favorite_names, 1):
                    print(f"  {i}. {n}")

        elif cmd == "rec_anime":
            if not favorite_ids:
                print("Add some favorites first (use add_fav).")
                continue
            print("Generating recommendations...")
            filters = get_filters()  # uses defaults defined in file
            num_recommendations = 20
            recommendations, scores, message = recommendation_system.get_recommendations(
                favorite_ids,
                num_recommendations=num_recommendations,
                filters=filters
            )
            display_recommendations(recommendations, favorite_names)
            print(message)

        elif cmd in ("help", "?"):
            print(banner)

        elif cmd in ("exit", "quit"):
            print("Goodbye.")
            break

        elif cmd == "":
            continue

        else:
            print("Unknown command. Type 'help' to see available commands.")


# rec_sys = init_rec_system()
# interactive_shell(rec_sys)
# ...existing code...
