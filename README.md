# AI Job Application Copilot

A multi-agent AI system built with CrewAI that automates job application analysis and preparation workflows. The system uses specialized AI agents to analyze resumes, parse job descriptions, perform gap analysis, generate learning plans, and create personalized cover letters.

## Features

- **Resume Analysis**: Extracts technical skills, experience, education, certifications, and achievements
- **Job Description Analysis**: Parses job requirements, required/preferred skills, and role expectations
- **Gap Analysis**: Compares candidate profile against job requirements with match percentage and priority gaps
- **Learning Plan Generation**: Creates actionable 30-day learning roadmaps to close skill gaps
- **Cover Letter Generation**: Writes personalized, compelling cover letters tailored to the job and candidate

## Architecture

The system uses 5 specialized AI agents working in sequence:

1. **Resume Analyst**: Extracts structured information from resumes
2. **Job Description Analyst**: Parses and extracts requirements from job descriptions
3. **Gap Analysis Specialist**: Compares profiles and identifies skill gaps
4. **Learning & Development Planner**: Creates 30-day learning plans
5. **Cover Letter Writer**: Generates personalized cover letters

## Setup

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Set up environment variables**:
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

3. **Prepare input files**:
Create `resume.txt` and `jd.txt` files in the project directory with your resume and job description content.

## Usage

```bash
python main.py
```

The system will:
1. Read your resume and job description
2. Execute all agents sequentially
3. Save outputs to the `outputs/` folder:
   - `01_resume_analysis.txt`
   - `02_jd_analysis.txt`
   - `03_gap_analysis.txt`
   - `04_prep_plan.txt`
   - `05_cover_letter.txt`
   - `structured_results.json` (all results in JSON format)

## Technologies

- **Python 3.11+**
- **CrewAI**: Multi-agent orchestration framework
- **LangChain**: LLM integration framework
- **Google Gemini API**: Large language model provider
- **python-dotenv**: Environment variable management

## Requirements

See `requirements.txt` for full dependency list.

## Output Structure

All outputs are saved in the `outputs/` folder:
- Individual text files for each analysis stage
- Structured JSON file containing all results for programmatic access

## License

Personal project - feel free to use and modify as needed.
