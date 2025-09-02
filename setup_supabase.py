from supabase_utils import ensure_table


def main():
    ensure_table()
    print("Ensured table 'chat_logs' exists (if permissions allow).")


if __name__ == "__main__":
    main()


