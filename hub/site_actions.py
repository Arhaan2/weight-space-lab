"""Shared GitHub form configuration for the website and issue templates."""

from urllib.parse import urlencode

ACTIONS = {
    "project": ("Propose a project", "Project proposal", "What question would the project investigate?"),
    "collaborator": ("Request collaborators", "Collaborator request", "What would you like help investigating?"),
    "replication": ("Submit a replication", "Replication", "Which result and protocol did you reproduce?"),
    "note": ("Submit a lab note", "Lab note draft", "Which method, observation or question does the note explain?"),
    "question": ("Discuss a question", "Project discussion", "What question should collaborators consider?"),
}


def issue_url(config, action, project="", question="", artifact=""):
    query = {"template": action + ".yml"}
    if project:
        query.update(title=f"[{ACTIONS[action][1]}] {project}", project=project)
    if question:
        query["question"] = question
    if artifact:
        query["artifact"] = artifact
    return config["repository"] + "/issues/new?" + urlencode(query)
