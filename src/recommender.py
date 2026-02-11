from collections import Counter

def build_high_pay_skillset(data):
    threshold = data["salary_clean"].median()
    high_pay = data[data["salary_clean"] > threshold]

    skills = []
    for s in high_pay["skills_list"]:
        skills.extend([i.lower() for i in s])

    top_skills = [skill for skill, _ in Counter(skills).most_common(20)]
    return top_skills

def recommend_skills(user_skills, market_skills):
    user_skills = [s.lower() for s in user_skills]
    recommendations = [skill for skill in market_skills if skill not in user_skills]
    return recommendations[:5]
